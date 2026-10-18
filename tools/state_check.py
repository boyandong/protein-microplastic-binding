import sys, json
sys.path.insert(0, "src")
from psbinder.systemstate import build_system_state, POLYMER_CHEMISTRY
from psbinder.patches import (patches_from_exposure, patches_from_sequence, patch_mechanism,
                              pool_patch_scores, build_state_graph, transport_regime)
from psbinder.inputs import read_proteins, surface_from_dict, environment_from_dict
from psbinder.structio import parse_pdb
from psbinder.surface import analyse_exposure

rec = read_proteins("inputs/query_002.fasta")[0]
surf = surface_from_dict(dict(polymer="PS", form="particle", functional_group="sulfate",
                              particle_diameter_nm=100.0, water_contact_angle_deg=85.0, zeta_potential_mv=-70.0))
env = environment_from_dict(dict(ph=7.0, ionic_strength_m=0.01, temperature_c=25,
    protein_concentration_mg_ml=0.1, plastic_concentration_mg_ml=0.1, incubation_time_h=18,
    solution_volume_ml=1.0))
res, src = parse_pdb("structures/2LYZ.pdb")
analysis = analyse_exposure(res, src, 7.0, sequence=rec.sequence)

state = build_system_state(rec, surf, env, analysis=analysis, structure_grade="exact_experimental")
print("SystemState protein:", json.dumps(state.protein.as_dict(), indent=2)[:400])
print()
print("material aromaticity A_M:", state.material.aromaticity_index, "| D_M:", state.material.hbond_donor, "| A_M^HB:", state.material.hbond_acceptor)
print("debye nm:", round(state.environment.debye_length_nm, 3), "kappa:", round(state.environment.kappa_per_nm, 4))
print("unidentified:", state.unidentified)
print()
patches = patches_from_exposure(analysis)
print("patches:", len(patches))
print("H + A <= 1 for all:", all(p.composition_sums_to_one for p in patches))
for p in patches[:4]:
    print("  patch %d n=%-3d H=%.3f A=%.3f D=%.3f A_hb=%.3f q=%+.2f" % (
        p.patch_id, len(p.residue_positions), p.H, p.A, p.D, p.A_hb, p.net_charge_e))
mechs = [patch_mechanism(p, state.material, state) for p in patches]
print()
print("patch mechanisms (first 3):")
for m in mechs[:3]:
    print("  ", json.dumps(m.as_dict()))
print()
scores = [m.x_hydrophobic + m.x_aromatic for m in mechs]
pooled, how = pool_patch_scores(scores)
print("pooled contact:", round(pooled, 4), "|", how)
print("transport:", json.dumps(transport_regime(state)))
graph = build_state_graph(state, has_structure=True)
print()
print("state graph nodes:", [n.name for n in graph.nodes])
print("transitions:", len(graph.transitions), "| identifiable:", sum(1 for t in graph.transitions if t.identifiable))
