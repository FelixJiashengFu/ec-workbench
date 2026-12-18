"""Built-in molecule presets and demo datasets for the ZAO Workbench UI.

Extracted from ``app/server.py`` for maintainability and zero-dependency imports.
"""

from __future__ import annotations

ENCODE_PRESETS = {
    "classic_drugs": {
        "label": "经典小分子药物 (8 个)",
        "items": [
            {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
            {"name": "Ibuprofen", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1"},
            {"name": "Paracetamol", "smiles": "CC(=O)Nc1ccc(O)cc1"},
            {"name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
            {"name": "Naproxen", "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1"},
            {"name": "Celecoxib", "smiles": "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1"},
            {"name": "Sildenafil", "smiles": "CCCc1nn(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(C)CC4)ccc3OCC)nc12"},
            {"name": "Imatinib", "smiles": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"},
        ],
    },
    "kinase_inhibitors": {
        "label": "激酶抑制剂 (6 个)",
        "items": [
            {"name": "Gefitinib", "smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"},
            {"name": "Erlotinib", "smiles": "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"},
            {"name": "Lapatinib", "smiles": "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1"},
            {"name": "Imatinib", "smiles": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"},
            {"name": "Dasatinib", "smiles": "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1"},
            {"name": "Sorafenib", "smiles": "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"},
        ],
    },
}

TRAIN_DEMO_ESOL = [
    {"name": "Paracetamol", "smiles": "CC(=O)Nc1ccc(O)cc1", "logS": -1.04},
    {"name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "logS": -0.96},
    {"name": "Theophylline", "smiles": "Cn1c(=O)c2[nH]cnc2n(C)c1=O", "logS": -1.39},
    {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "logS": -1.66},
    {"name": "Salicylic acid", "smiles": "O=C(O)c1ccccc1O", "logS": -1.80},
    {"name": "Phenobarbital", "smiles": "CCC1(c2ccccc2)C(=O)NC(=O)NC1=O", "logS": -2.32},
    {"name": "Carbamazepine", "smiles": "NC(=O)N1c2ccccc2C=Cc2ccccc21", "logS": -3.14},
    {"name": "Phenytoin", "smiles": "O=C1NC(=O)C(c2ccccc2)(c2ccccc2)N1", "logS": -3.99},
    {"name": "Ibuprofen", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "logS": -3.59},
    {"name": "Naproxen", "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "logS": -4.16},
    {"name": "Indomethacin", "smiles": "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1", "logS": -5.06},
    {"name": "Diclofenac", "smiles": "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl", "logS": -5.09},
    {"name": "Celecoxib", "smiles": "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1", "logS": -4.92},
    {"name": "Furosemide", "smiles": "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl", "logS": -3.72},
    {"name": "Sulfamethoxazole", "smiles": "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1", "logS": -2.62},
    {"name": "Trimethoprim", "smiles": "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC", "logS": -2.86},
    {"name": "Ciprofloxacin", "smiles": "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O", "logS": -3.60},
    {"name": "Metoprolol", "smiles": "COCCc1ccc(OCC(O)CNC(C)C)cc1", "logS": -1.20},
    {"name": "Propranolol", "smiles": "CC(C)NCC(O)COc1cccc2ccccc12", "logS": -3.63},
    {"name": "Atenolol", "smiles": "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1", "logS": -1.30},
    {"name": "Diazepam", "smiles": "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21", "logS": -3.75},
    {"name": "Lorazepam", "smiles": "O=C1NC(O)N=C(c2ccccc2Cl)c2cc(Cl)ccc21", "logS": -3.60},
    {"name": "Warfarin", "smiles": "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O", "logS": -4.26},
    {"name": "Ketoconazole", "smiles": "CC(=O)N1CCN(c2ccc(OCC3COC(Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1", "logS": -4.80},
]

SCAFFOLD_PRESET = [
    {"name": "Aspirin (苯环)", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    {"name": "Isoniazid (吡啶)", "smiles": "NNC(=O)c1ccncc1"},
    {"name": "Nicotinamide (吡啶)", "smiles": "NC(=O)c1cccnc1"},
    {"name": "Cyclohexyl-acid (环己烷)", "smiles": "O=C(O)CC1CCCCC1"},
    {"name": "Piperidine-amide (哌啶)", "smiles": "CC(=O)N1CCCCC1"},
    {"name": "Indole-3-acetic (吲哚)", "smiles": "O=C(O)Cc1c[nH]c2ccccc12"},
    {"name": "Benzimidazole-deriv (苯并咪唑)", "smiles": "Cc1nc2ccccc2[nH]1"},
    {"name": "Ibuprofen (对位烷基苯)", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1"},
    {"name": "Naproxen (萘环)", "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1"},
    {"name": "Propranolol (萘氧链)", "smiles": "CC(C)NCC(O)COc1cccc2ccccc12"},
    {"name": "Valproic acid (无环)", "smiles": "CCCC(CCC)C(=O)O"},
    {"name": "Gabapentin-open (无环对照)", "smiles": "CC(C)CC(=O)NCC(=O)O"},
]
