"""Label OWT-T5 shards with the chosen topic labeler (soft AG-News probabilities).

Writes document-level mean class probabilities in shard row order with the
source shard hash. Text is reconstructed with the ELF T5 tokenizer.
"""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow as pa
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from td_elf.data_identity import (
    ENCODER_ID, ENCODER_REVISION, LABELER_ID, LABELER_REVISION,
    label_path, load_labels, shard_sha256,
)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--docs-per-step", type=int, default=2048)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t5 = AutoTokenizer.from_pretrained(ENCODER_ID, revision=ENCODER_REVISION)
    tok = AutoTokenizer.from_pretrained(LABELER_ID, revision=LABELER_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        LABELER_ID, revision=LABELER_REVISION
    ).cuda().eval().half()
    ncls = model.config.num_labels
    for shard in a.shards:
        name = Path(shard).stem
        dest = label_path(shard, a.out)
        digest = shard_sha256(shard)
        table = pa.ipc.open_stream(pa.memory_map(shard)).read_all()
        if dest.exists():
            load_labels(dest, digest, table.num_rows, ncls)
            print("verified", dest.name)
            continue
        ids_col = table.column("input_ids")
        probs = np.zeros((table.num_rows, ncls), np.float32)
        for s in range(0, table.num_rows, a.docs_per_step):
            rows = range(s, min(s + a.docs_per_step, table.num_rows))
            texts = t5.batch_decode([ids_col[i].as_py() for i in rows], skip_special_tokens=True)
            enc = tok(texts, add_special_tokens=False)["input_ids"]
            chunks, owner = [], []
            for j, ids in enumerate(enc):
                ids = ids or [tok.unk_token_id]
                for c in range(0, len(ids), 510):
                    chunks.append(tok.build_inputs_with_special_tokens(ids[c:c + 510]))
                    owner.append(j)
            order = np.argsort([len(c) for c in chunks])  # length-sorted batches
            cp = np.zeros((len(chunks), ncls), np.float32)
            for b in range(0, len(order), a.bs):
                idx = order[b:b + a.bs]
                batch = tok.pad({"input_ids": [chunks[i] for i in idx]}, return_tensors="pt").to("cuda")
                cp[idx] = model(**batch).logits.float().softmax(-1).cpu().numpy()
            owner = np.array(owner)
            agg = np.zeros((len(rows), ncls), np.float32)
            np.add.at(agg, owner, cp)
            probs[s:s + len(rows)] = agg / np.bincount(owner, minlength=len(rows))[:, None]
            if s % (a.docs_per_step * 10) == 0:
                print(name, s, "/", table.num_rows, flush=True)
        with NamedTemporaryFile(dir=dest.parent) as output:
            np.savez(output, probs=probs.astype(np.float16), shard_sha256=digest,
                     encoder_revision=ENCODER_REVISION, labeler_revision=LABELER_REVISION)
            output.flush()
            os.link(output.name, dest)
        print("wrote", dest.name)


if __name__ == "__main__":
    main()
