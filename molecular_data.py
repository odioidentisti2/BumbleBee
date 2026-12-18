import torch
from torch_geometric.data import Data, Dataset as PyGDataset
from torch_geometric.loader import  DataLoader
from rdkit import Chem
from rdkit.Chem.SaltRemover import SaltRemover
from dataclasses import dataclass, field

import reproducibility
import input_data

# Logging
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')  # Disable warnings
from logging_config import getLogger
logger = getLogger(__name__)


# Atoms explicitly encoded (+ fallback category)
ELEMENTS = ['H', 'Li', 'B', 'C', 'N', 'O', 'F', 'Na', 'Mg', 'Si', 'P', 'S', \
            'Cl', 'K', 'Ca', 'Cr', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Se', 'Br', \
            'Sn', 'I']  # Ge, As, Pb, Hg ?
ATOMIC_NUMBERS = [Chem.GetPeriodicTable().GetAtomicNumber(element) for element in ELEMENTS]


def encoding(value, allowed_values):
    """
    Return one-hot encoding of value. 
    Add an extra category for "other" if value is not in allowed_values
    """
    if value not in allowed_values:
        # logger.debug(f"WARNING: {value} not in {allowed_values}")  # DEBUG
        # HybridizationType = UNSPECIFIED is the only "other", I should probably encode it
        return [0] * len(allowed_values) + [1]  # last category is "other"
    else:
        return [float(value == v) for v in allowed_values] + [0]
    # In the ESA repo this is implemented weirdly: the "other" category is not extra 
    # but it overwrites the last category, even if that is quite ok for positive choices, 
    # for "formal_charge": [-1, -2, 1, 2, 0] any other charge (like -3 or +3) is mapped 
    # the same way as 0 charge.... ASK the developers!

def atom_features(atom):
    return (
        # encoding(atom.GetAtomicNum(), list(range(1, 54))) +  # 53 + 1
        encoding(atom.GetAtomicNum(), ATOMIC_NUMBERS) +  # 25 + 1

        # WARNING: TotalDegree and TotalValence can't be 0 because the mol would be rejected (atom with no bonds)
        encoding(atom.GetTotalDegree(), [0, 1, 2, 3, 4, 5]) +  # 6 + 1
        # encoding(atom.GetTotalValence(), [1, 2, 3, 4, 5, 6]) +  # 6 + 1

        encoding(atom.GetFormalCharge(), [-2, -1, 0, 1, 2]) +  # 5 + 1
        encoding(atom.GetTotalNumHs(), [0, 1, 2, 3, 4]) +  # 5 + 1
        encoding(atom.GetChiralTag(), [
            Chem.rdchem.CHI_UNSPECIFIED,
            Chem.rdchem.CHI_TETRAHEDRAL_CW,
            Chem.rdchem.CHI_TETRAHEDRAL_CCW,
            ]) +  # 3 + 1
        encoding(atom.GetHybridization(), [
            Chem.rdchem.HybridizationType.UNSPECIFIED,
            Chem.rdchem.HybridizationType.SP,
            Chem.rdchem.HybridizationType.SP2,
            Chem.rdchem.HybridizationType.SP3,
            Chem.rdchem.HybridizationType.SP3D,  # rare
            Chem.rdchem.HybridizationType.SP3D2,  # rare
            # OTHER: S, SP2D
            ]) +  # 6 + 1
        [float(atom.GetIsAromatic())]  # 1
    )

def bond_features(bond):
    return (
        encoding(bond.GetBondType(), [
            Chem.rdchem.BondType.SINGLE,
            Chem.rdchem.BondType.DOUBLE,
            Chem.rdchem.BondType.TRIPLE,
            Chem.rdchem.BondType.AROMATIC
        ]) +  # 4 + 1
        [float(bond.GetIsConjugated()),  # 1
         float(bond.IsInRing())]  # 1
    )

_mol = Chem.MolFromSmiles("CC")
ATOM_DIM = len(atom_features(_mol.GetAtomWithIdx(0)))
BOND_DIM = len(bond_features(_mol.GetBondWithIdx(0)))


@dataclass(eq=False)
class Structure:
    smiles: str
    id: str = ''
    label: str = ''
    target_str: str = ''
    graph: Data | None = field(default=None, repr=False)


# ESA/data_loading/transforms.py > add_chemprop_features
def smiles2graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Salt removal
    if '.' in smiles:
        mol = SaltRemover().StripMol(mol)
        if len(Chem.GetMolFrags(mol)) > 1:  # Disconnected
            return None
        else:
            logger.info(f"Removed salts from: {smiles}")

    mol = Chem.AddHs(mol)

    adj_matrix = Chem.rdmolops.GetAdjacencyMatrix(mol)
    node_attr = torch.tensor([atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float)
    edge_index = torch.nonzero(torch.from_numpy(adj_matrix)).T  # Symmetric edge index src/dst [2, num_edges]    
    edge_attr = torch.tensor([
        bond_features(mol.GetBondBetweenAtoms(src.item(), dst.item()))
        for src, dst in edge_index.T
    ], dtype=torch.float)
    return Data(x=node_attr, edge_index=edge_index, edge_attr=edge_attr, mol=mol)


class _Dataset(PyGDataset):
    def __init__(self, smiles_list, labels, ids):
        super().__init__()
        self.generator = reproducibility.torch_generator()
        self.structures = []
        self.graphs = []      # valid graphs
        self.label_set = input_data.distinct_labels(labels)
        self.is_binary = (len(self.label_set) == 2)
        self.is_numeric = input_data.is_numeric(labels)
        
        for i, smiles in enumerate(smiles_list):
            s = Structure(smiles=smiles,
                label=labels[i] if labels else '',
                id=ids[i] if ids else '')
            self.structures.append(s)

            g = smiles2graph(smiles)

            # Sanity check: structure
            if not (g
                    and len(g.x.shape) == 2 and g.x.shape[1] == ATOM_DIM
                    and len(g.edge_attr.shape) == 2 and g.edge_attr.shape[1] == BOND_DIM):
                logger.info(f"[invalid SMILES] Discarded: {smiles}")
                continue

            # Finalizing graph
            s.graph = g
            g.structure = s  # circular pointer!
            g.idx = len(self.graphs)
            self.graphs.append(g)

        if not self.graphs:
            raise ValueError("No valid structures. Check input file.")
                
    def set_target(self, binary_map=None):
        for g in self.graphs:
            if binary_map:
                assert self.label_set.issubset(binary_map)
                number = binary_map[g.structure.label]
                g.structure.target_str = f"{number:+}" if number != 0 else "0"  # binary: signed numerical target label
            else:
                assert self.is_numeric
                number = float(g.structure.label)
                g.structure.target_str = g.structure.label  # regression: as is
            g.y = torch.tensor(number, dtype=torch.float)

    def len(self):
        return len(self.graphs)

    def get(self, idx):
        return self.graphs[idx]
    
    def get_loader(self, batch_size, is_train=False):
        self.generator = reproducibility.torch_generator()
        return DataLoader(self, batch_size, 
                          shuffle = is_train, 
                          drop_last= is_train and len(self) > batch_size,
                          generator=self.generator)


class _InjectedDataset(_Dataset):
    injection_probability = 0.001

    def __init__(self, smiles, labels, ids):
        super().__init__(smiles, labels, ids)
        self.inject = False
        self.inject_generator = reproducibility.torch_generator()
        self.injected_value = None

    def set_target(self, binary_map=None):
        super().set_target(binary_map)
        if binary_map:
            targets = binary_map.values()
        else:
            targets = [g.y.item() for g in self.graphs]
        self.injected_value = sum(targets) / len(targets)  # neutral value
        
    def get(self, idx):
        data = super().get(idx)
        if self.inject and \
            torch.rand(1, generator=self.inject_generator).item() < self.injection_probability:
            data = data.clone()
            data.x = torch.zeros_like(data.x)
            data.edge_attr = torch.zeros_like(data.edge_attr)
            # Inject baseline target
            data.y = torch.tensor(self.injected_value, dtype=torch.float)
        return data
        
    def get_loader(self, batch_size, is_train=False):
        self.inject = is_train
        self.inject_generator = reproducibility.torch_generator()
        return super().get_loader(batch_size, is_train)


class Trainingset(_InjectedDataset):
    def __init__(self, 
                 smiles: list[str], 
                 labels: list[str], 
                 ids: list[str] = []):
        super().__init__(smiles, labels, ids)
        if not self.is_binary and not self.is_numeric:
            raise ValueError(f"Target is neither binary nor numeric-only.")


class Testset(_Dataset):
    def __init__(self, 
                 smiles: list[str], 
                 labels: list[str] = [], 
                 ids: list[str] = []):
        super().__init__(smiles, labels, ids)
        self.is_blind = not labels
        self.logits = None  # To store predictions
    
    def set_target(self, binary_map=None):
        if self.is_blind:
            raise ValueError("Blind test set has no target")
        super().set_target(binary_map)








# def encoding(value, choices, include_unknown=True):
    # # Return one-hot encoding of value in choices with an extra category for "other" if value is not in choices
    # # alternative version where the extra "other" category is optional
    # encoding = [int(value == s) for s in choices]
    # if include_unknown:
    #     if any(encoding):
    #         encoding += [0]
    #     else:
    #         encoding += [1]
    # return encoding
