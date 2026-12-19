import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator

_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def smiles_to_fp(smiles):
    """SMILES string -> 2048-bit Morgan fingerprint, or None if invalid."""
    if not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return _GEN.GetFingerprintAsNumPy(mol).astype(np.float32)


def drug_likeness(mol):
    """Lipinski rule-of-five properties. Pass = at most 1 violation."""
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    return {
        "mol_weight": round(mw, 2),
        "logp": round(logp, 2),
        "h_donors": hbd,
        "h_acceptors": hba,
        "lipinski_violations": violations,
        "lipinski_pass": violations <= 1,
    }