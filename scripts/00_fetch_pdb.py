"""Stage-1 pretraining data: public PDB protein-RNA complexes (RNA only, no DNA/hybrids).

Steps (resume-safe, polite to the server):
  1. RCSB search: entries with protein + nucleic acid ("protein/NA", DNA or RNA), X-ray or EM, resolution <= 3.5 A,
     <= 2000 deposited polymer residues (drops ribosomes, spliceosomes and other giant assemblies).
     RNA is selected in step 3 from the chain types (DNA-only complexes drop out there).
  2. GraphQL metadata: chains, sequences, lengths -> pdb_rna/meta.jsonl
  3. Size filter (>= 1 protein chain of 5-800 aa and >= 1 RNA chain of 5-500 nt, as in the FAFormer paper) -> pdb_rna/selected_ids.txt
  4. Download mmCIF (gz) for the selected ids -> pdb_rna/raw/

NOT done here (done at training time): removing the three assay coat proteins and their homologs, and clustering by
sequence identity. Only public structures are fetched; no project data is sent to RCSB.
usage: fetch_pdb_rna_complexes.py OUTDIR
"""
import json, os, sys, time, urllib.request

out = sys.argv[1]
os.makedirs(os.path.join(out, "raw"), exist_ok=True)


def post(url, obj, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, json.dumps(obj).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read()
            return json.loads(body) if body else {}
        except Exception as e:  # noqa: BLE001
            print("retry", k, e, flush=True); time.sleep(5 * (k + 1))
    raise RuntimeError("giving up on " + url)


meta_path = os.path.join(out, "meta.jsonl")
if not os.path.exists(meta_path):
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_composition", "operator": "exact_match", "value": "protein/NA"}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 3.5}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.deposited_polymer_monomer_count", "operator": "less_or_equal", "value": 2000}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "in", "value": ["X-RAY DIFFRACTION", "ELECTRON MICROSCOPY"]}},
    ]}, "request_options": {"return_all_hits": True}, "return_type": "entry"}
    ids = [h["identifier"] for h in post("https://search.rcsb.org/rcsbsearch/v2/query", q).get("result_set", [])]
    print(f"search: {len(ids)} entries", flush=True)
    gq = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id
      rcsb_entry_info{experimental_method resolution_combined deposited_polymer_monomer_count}
      rcsb_accession_info{initial_release_date}
      polymer_entities{rcsb_polymer_entity_container_identifiers{entity_id auth_asym_ids}
        entity_poly{rcsb_entity_polymer_type pdbx_seq_one_letter_code_can}
        rcsb_polymer_entity{pdbx_description}}}}"""
    with open(meta_path + ".tmp", "w") as f:
        for i in range(0, len(ids), 100):
            for e in post("https://data.rcsb.org/graphql", {"query": gq, "variables": {"ids": ids[i:i + 100]}})["data"]["entries"]:
                f.write(json.dumps(e) + "\n")
            print(f"metadata {min(i + 100, len(ids))}/{len(ids)}", flush=True)
    os.replace(meta_path + ".tmp", meta_path)

sel = []
for ln in open(meta_path):
    e = json.loads(ln)
    prot = [x for x in e["polymer_entities"] if x["entity_poly"]["rcsb_entity_polymer_type"] == "Protein"
            and 5 <= len(x["entity_poly"]["pdbx_seq_one_letter_code_can"]) <= 800]
    rna = [x for x in e["polymer_entities"] if x["entity_poly"]["rcsb_entity_polymer_type"] == "RNA"
           and 5 <= len(x["entity_poly"]["pdbx_seq_one_letter_code_can"]) <= 500]
    if prot and rna:
        sel.append(e["rcsb_id"])
open(os.path.join(out, "selected_ids.txt"), "w").write("\n".join(sel) + "\n")
print(f"selected after size filter: {len(sel)}", flush=True)

n = 0
for i, pid in enumerate(sel):
    dst = os.path.join(out, "raw", f"{pid}.cif.gz")
    if os.path.exists(dst):
        continue
    try:
        with urllib.request.urlopen(f"https://files.rcsb.org/download/{pid}.cif.gz", timeout=60) as r, open(dst + ".tmp", "wb") as fh:
            fh.write(r.read())
        os.replace(dst + ".tmp", dst); n += 1
    except Exception as e:  # noqa: BLE001
        print("download failed", pid, e, flush=True)
        if os.path.exists(dst + ".tmp"): os.remove(dst + ".tmp")
    time.sleep(0.15)
    if (i + 1) % 200 == 0:
        print(f"downloaded {i + 1}/{len(sel)}", flush=True)
print(f"DONE: {len(os.listdir(os.path.join(out, 'raw')))} files in raw/", flush=True)
