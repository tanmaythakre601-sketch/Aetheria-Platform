from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import subprocess
import os
import urllib.request
import numpy as np
import platform
from rdkit import Chem
from rdkit.Chem import AllChem

app = FastAPI()

# Allow Cloudflare to talk to Render
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- CLOUD OS DETECTION ENGINE ---
if platform.system() == "Windows":
    VINA_EXE = os.path.join(BASE_DIR, "vina.exe")
else:
    VINA_EXE = os.path.join(BASE_DIR, "vina")
    # If on Render (Linux) and Vina doesn't exist, download it!
    if not os.path.exists(VINA_EXE):
        print("Linux OS detected. Downloading Vina binary...")
        url = "https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v1.2.5/vina_1.2.5_linux_x86_64"
        urllib.request.urlretrieve(url, VINA_EXE)
        os.chmod(VINA_EXE, 0o755)

class DockingRequest(BaseModel):
    pdb_id: str
    smiles: str

def fetch_pdb_from_rcsb(pdb_id: str) -> str:
    pdb_id = pdb_id.strip().lower()
    local_pdb = os.path.join(BASE_DIR, f"{pdb_id}.pdb")
    if not os.path.exists(local_pdb):
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb_id}.pdb", local_pdb)
    return local_pdb

def compute_protein_centroid(pdb_file: str):
    coords = []
    with open(pdb_file, "r") as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                try: coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                except ValueError: continue
    if not coords: return 0.0, 0.0, 0.0, 20.0, 20.0, 20.0
    arr = np.array(coords)
    center = np.mean(arr, axis=0)
    dims = np.max(arr, axis=0) - np.min(arr, axis=0) + 15.0 
    return center[0], center[1], center[2], dims[0], dims[1], dims[2]

def convert_pdb_to_pdbqt(input_pdb: str, output_pdbqt: str, is_ligand=False):
    autodock_map = {"H":"H", "C":"C", "N":"N", "O":"O", "S":"S", "P":"P", "F":"F", "CL":"Cl", "BR":"Br", "I":"I", "ZN":"Zn", "MG":"Mg"}
    torsions = 0
    if is_ligand:
        try:
            mol = Chem.MolFromPDBFile(input_pdb, removeHs=False)
            if mol: torsions = AllChem.CalcNumRotatableBonds(mol)
        except: torsions = 4
    try:
        with open(input_pdb, "r") as pdb, open(output_pdbqt, "w") as pdbqt:
            if is_ligand: pdbqt.write("ROOT\n")
            for line in pdb:
                if line.startswith(("ATOM", "HETATM")):
                    rec = line[:6].strip()
                    try: aid = int(line[6:11].strip())
                    except: aid = 1
                    aname = line[12:16]
                    rname = line[17:20].strip()
                    chain = line[21].strip() or "A"
                    try: rseq = int(line[22:26].strip())
                    except: rseq = 1
                    try: x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                    except: continue
                    elem = line[76:78].strip()
                    if not elem: elem = ''.join([c for c in aname if c.isalpha()])[0]
                    elem = ''.join([c for c in elem if c.isalpha()]).upper()
                    vtype = autodock_map.get(elem, elem.title())
                    if elem == "C" and "AR" in aname.upper(): vtype = "A"
                    pdbqt.write(f"{rec:<6}{aid:>5} {aname:<4} {rname:>3} {chain}{rseq:>4}    {x:>8.3f}{y:>8.3f}{z:>8.3f}{1.00:>6.2f}{0.00:>6.2f}    +0.000 {vtype:<2}\n")
            if is_ligand:
                pdbqt.write("ENDROOT\n")
                pdbqt.write(f"TORSDOF {torsions}\n")
            else: pdbqt.write("ENDMDL\n")
        return True
    except: return False

def convert_smiles_to_pdbqt(smiles_string: str, output_filename: str):
    try:
        mol = Chem.MolFromSmiles(smiles_string)
        if not mol: return False
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        AllChem.MMFFOptimizeMolecule(mol)
        temp_pdb = os.path.join(BASE_DIR, "temp_ligand.pdb")
        Chem.MolToPDBFile(mol, temp_pdb)
        convert_pdb_to_pdbqt(temp_pdb, output_filename, is_ligand=True)
        if os.path.exists(temp_pdb): os.remove(temp_pdb)
        return True
    except: return False

def parse_pdbqt_coordinates(filepath: str):
    atoms = []
    if not os.path.exists(filepath): return atoms
    with open(filepath, "r") as f:
        for line in f.read().split("\n"):
            if line.startswith(("ATOM", "HETATM")):
                try:
                    x, y, z = float(line[30:38].strip()), float(line[38:46].strip()), float(line[46:54].strip())
                    element = line[76:78].strip().upper()
                    atoms.append({"coord": np.array([x, y, z]), "element": element, "res": f"{line[17:20].strip()}{line[22:26].strip()}"})
                except ValueError: continue
    return atoms

def compute_spatial_interactions(receptor_file: str, ligand_file: str):
    interactions = []
    receptor_atoms = parse_pdbqt_coordinates(receptor_file)
    ligand_atoms = parse_pdbqt_coordinates(ligand_file)
    seen = set()
    for l_at in ligand_atoms:
        for r_at in receptor_atoms:
            dist = np.linalg.norm(l_at["coord"] - r_at["coord"])
            if dist < 3.8: 
                res_id = r_at["res"]
                if res_id in seen: continue
                if l_at["element"] in ["N", "O", "F", "S"] and r_at["element"] in ["N", "O", "F", "S"]: b_type = "Hydrogen Bond"
                elif "A" in r_at["element"] or (l_at["element"] == "C" and r_at["element"] == "C" and any(aro in r_at["res"] for aro in ["PHE", "TYR", "TRP"])): b_type = "pi-Stacking / Hydrophobic"
                else: b_type = "van der Waals Contact"
                seen.add(res_id)
                interactions.append({"contact": res_id, "type": b_type, "distance": round(dist, 2)})
    return interactions

@app.post("/dock")
async def run_docking(request: DockingRequest):
    try:
        prot_pdbqt = os.path.join(BASE_DIR, "protein.pdbqt")
        lig_pdbqt = os.path.join(BASE_DIR, "ligand.pdbqt")
        out_pdbqt = os.path.join(BASE_DIR, "docking_poses.pdbqt")

        local_pdb = fetch_pdb_from_rcsb(request.pdb_id)
        convert_pdb_to_pdbqt(local_pdb, prot_pdbqt)
        
        if not convert_smiles_to_pdbqt(request.smiles, lig_pdbqt):
            raise HTTPException(status_code=400, detail="Invalid SMILES string")

        cx, cy, cz, sx, sy, sz = compute_protein_centroid(local_pdb)

        if not os.path.exists(VINA_EXE):
             raise HTTPException(status_code=500, detail="Vina executable not found!")

        vina_cmd = [
            VINA_EXE, "--receptor", prot_pdbqt, "--ligand", lig_pdbqt, 
            "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz), 
            "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz), 
            "--exhaustiveness", "8", "--out", out_pdbqt
        ]

        process = subprocess.run(vina_cmd, capture_output=True, text=True)
        if process.returncode != 0: raise HTTPException(status_code=500, detail=f"Vina failed: {process.stderr}")

        top_score = 0.0
        for line in process.stdout.split("\n"):
            if line.strip().startswith("1"):
                parts = line.split()
                if len(parts) >= 2: top_score = float(parts[1]); break
        
        interactions = compute_spatial_interactions(prot_pdbqt, out_pdbqt)

        return {
            "status": "success", "score": top_score,
            "grid": {"cx": cx, "cy": cy, "cz": cz, "sx": sx, "sy": sy, "sz": sz},
            "interactions": interactions
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))