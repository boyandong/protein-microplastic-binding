PRAGMA foreign_keys = ON;

CREATE TABLE protein (
    protein_id TEXT PRIMARY KEY,
    uniprot_id TEXT,
    name TEXT,
    organism TEXT,
    sequence TEXT NOT NULL,
    construct_sequence TEXT,
    source_type TEXT NOT NULL CHECK (source_type IN ('natural protein', 'peptide', 'engineered')),
    modifications TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE plastic (
    plastic_id TEXT PRIMARY KEY,
    polymer_type TEXT NOT NULL CHECK (polymer_type IN ('PS', 'PE', 'PET', 'PMMA', 'PVC', 'PP', 'OTHER')),
    particle_size_value REAL,
    particle_size_unit TEXT,
    shape TEXT,
    surface_charge TEXT,
    surface_modification TEXT,
    weathering_state TEXT,
    supplier TEXT
);

CREATE TABLE experiment (
    experiment_id TEXT PRIMARY KEY,
    protein_id TEXT NOT NULL REFERENCES protein(protein_id),
    plastic_id TEXT NOT NULL REFERENCES plastic(plastic_id),
    protein_concentration REAL,
    protein_concentration_unit TEXT,
    plastic_concentration REAL,
    plastic_concentration_unit TEXT,
    ph REAL,
    ionic_strength REAL,
    temperature_c REAL,
    incubation_time_h REAL,
    buffer TEXT,
    replicates INTEGER CHECK (replicates IS NULL OR replicates > 0),
    assay_method TEXT,
    batch_id TEXT,
    blinded INTEGER NOT NULL DEFAULT 0 CHECK (blinded IN (0, 1)),
    reference TEXT
);

CREATE TABLE observation (
    observation_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiment(experiment_id),
    binding_value REAL,
    binding_unit TEXT,
    removal_value REAL,
    removal_unit TEXT,
    aggregation_value REAL,
    aggregation_unit TEXT,
    zeta_change_mv REAL,
    particle_size_change REAL,
    particle_size_change_unit TEXT,
    qualitative_label TEXT CHECK (qualitative_label IN ('positive', 'negative', 'unknown')),
    variance REAL,
    notes TEXT
);

CREATE TABLE evidence (
    evidence_id TEXT PRIMARY KEY,
    observation_id TEXT NOT NULL REFERENCES observation(observation_id),
    evidence_type TEXT NOT NULL CHECK (evidence_type IN ('direct experiment', 'simulation', 'literature inference')),
    evidence_quality TEXT NOT NULL CHECK (evidence_quality IN ('A', 'B', 'C', 'D')),
    label_status TEXT NOT NULL CHECK (label_status IN ('positive', 'negative', 'unknown')),
    curation_status TEXT NOT NULL DEFAULT 'unreviewed' CHECK (curation_status IN ('unreviewed', 'reviewed', 'excluded')),
    curator_note TEXT
);

CREATE TABLE sequence_region (
    region_id TEXT PRIMARY KEY,
    protein_id TEXT NOT NULL REFERENCES protein(protein_id),
    start_position INTEGER NOT NULL CHECK (start_position > 0),
    end_position INTEGER NOT NULL CHECK (end_position >= start_position),
    region_sequence TEXT NOT NULL,
    region_type TEXT NOT NULL CHECK (region_type IN ('predicted hotspot', 'experimental hotspot', 'domain', 'other')),
    experimental_support TEXT,
    predicted_hotspot_score REAL
);

CREATE INDEX idx_experiment_pair ON experiment(protein_id, plastic_id);
CREATE INDEX idx_evidence_label ON evidence(label_status, evidence_type);

