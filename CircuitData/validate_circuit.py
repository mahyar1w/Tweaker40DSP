#!/usr/bin/env python3
"""Standalone validator and self-check for Tweaker40DSP CircuitData files."""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_SCHEMA = HERE / "schema.json"
DEFAULT_DATA = HERE / "input_stage_v1.json"
DEFAULT_AUDIT = HERE / "wave2_v1a_audit.json"
DEFAULT_PREAMP_FULL = HERE / "preamp_full_v1.json"
DEFAULT_POWER_AMP = HERE / "power_amp_v1.json"
DEFAULT_FX_LOOP = HERE / "fx_loop_v1.json"
DEFAULT_SPICE = (
    HERE / "Spice" / "v1a_stage_hot.cir",
    HERE / "Spice" / "v1a_stage_clean.cir",
    HERE / "Spice" / "preamp_full_usa.cir",
    HERE / "Spice" / "preamp_full_ac.cir",
    HERE / "Spice" / "preamp_full_brit.cir",
    HERE / "Spice" / "power_amp_vintage.cir",
    HERE / "Spice" / "power_amp_modern.cir",
    HERE / "Spice" / "fx_loop_bypass.cir",
    HERE / "Spice" / "fx_loop_active_inst.cir",
    HERE / "Spice" / "fx_loop_active_line.cir",
)
EXPECTED_V1A_SPICE_REFDES = {
    "R43": "4.7k",
    "C44": "10u",
    "R45": "100k",
    "C47": "470p",
    "R38": "2.7k",
    "C30": "0.68u",
    "R18": "56k",
    "R25": "10k",
    "R24": "150k",
    "R31": "10k",
    "C45": "0.022u",
    "R33": "470k",
}
EXPECTED_PREAMP_FULL_SPICE_REFDES = {
    "R43_PRE1": "4.7k",
    "C44_PRE1": "10u",
    "R45_PRE1": "100k",
    "C47_PRE1": "470p",
    "R38_PRE1": "2.7k",
    "C30_PRE1": "0.68u",
    "R18_PRE1": "56k",
    "R25_PRE1": "10k",
    "R24_PRE1": "150k",
    "R31_PRE1": "10k",
    "C45_PRE1": "0.022u",
    "R33_PRE1": "470k",
    "R26_PRE1": "470k",
    "C23_PRE1": "470p",
    "R27_PRE1": "220k",
    "R20_PRE1": "4.7Meg",
    "R40_PRE1": "100k",
    "C40_PRE1": "470p",
    "R28_PRE1": "1.5k",
    "C28_PRE1": "10u",
    "C34_PRE1": "0.1u",
    "R29_PRE1": "4.7Meg",
    "R10_PRE1": "56k",
    "R2_PRE1": "33k",
    "C10_PRE1": "470p",
    "C5_PRE1": "180p",
    "C11_PRE1": "560p",
    "R9_PRE1": "10Meg",
    "C3_PRE1": "0.022u",
    "C4_PRE1": "0.018u",
    "R3_PRE1": "1Meg",
    "R18_PRE2": "10k",
    "C9_PRE2": "10u",
    "R21_PRE2": "470k",
    "R20_PRE2": "10k",
    "R19_PRE2": "100",
    "C8_PRE2": "10u",
    "R17_PRE2": "220k",
    "R12_PRE2": "220k",
    "R10_PRE2": "220k",
    "C6_PRE2": "250p",
    "C5_PRE2": "0.0047u",
    "R15_PRE2": "100k",
    "R9_PRE2": "1Meg",
    "C4_PRE2": "10u",
    "R16_PRE2": "470k",
    "R13_PRE2": "10k",
    "R11_PRE2": "47k",
    "C3_PRE2": "22p",
    "R7_PRE2": "10k",
    "C1_PRE2": "10u",
    "R8_PRE2": "4.7k",
    "C2_PRE2": "10u",
    "C7_PRE2": "0.027u",
    "R14_PRE2": "10k",
}
EXPECTED_ANOMALY_MODES = {
    "C7_shunt": {"schematic_literal", "omitted_np"},
    "RL5_channel_bridge": {"schematic_literal", "functional_bridged"},
    "RL4_gain_select": {"CH1_VR2", "CH2_VR1"},
    "RL3_clean_hot": {"HOT", "CLEAN"},
}
EXPECTED_WAVE3_ANOMALY_MODES = {
    **EXPECTED_ANOMALY_MODES,
    "RL2_v1b_clean_hot": {"schematic_literal", "CLEAN", "HOT"},
    "PRE1_RL1_master_bridge": {"schematic_literal", "CH1_VR7", "CH2_VR6"},
    "PRE2_CN4_wiring": {"connected_verified", "isolated_inventory_note"},
}
EXPECTED_POWER_ANOMALY_MODES = {
    "PRE1_R41_value": {"schematic_literal", "resolved_470R"},
    "PWR_RL2_nfb_spdt_vs_shunt": {"schematic_literal", "wave4_2switch_model"},
    "PWR_V4_heater_wiring": {"schematic_literal", "idealized_fixed_emission"},
    "JACK_RL1_contact_wiring": {"schematic_literal", "functional_closed"},
}
EXPECTED_FX_LOOP_ANOMALY_MODES = {
    "PWR_V3B_cathode_grid_return_agnd": {"schematic_literal", "resolved_agnd"},
    "PWR_V3_heater_and_RL1_2L": {"schematic_literal", "wave5_mna_model"},
    "PWR_U2A_bias_and_SW1_level": {"schematic_literal", "wave5_mna_model"},
}
EXPECTED_FX_LOOP_SPICE_REFDES = {
    "R28_PWR": "4.7k",
    "C25_PWR": "10u",
    "C10_PWR": "0.1u",
    "C6_PWR": "22u",
    "R58_PWR": "10k",
    "C36_PWR": "0.01u",
    "R40_PWR": "560.0",
    "R66_PWR": "33k",
    "R60_PWR": "1Meg",
    "C26_PWR": "0.22u",
    "R29_PWR": "470k",
    "R23_PWR": "220k",
    "R11_PWR": "470k",
    "R18_PWR": "22k",
    "C8_PWR": "0.1u",
    "R1_PWR": "470k",
    "R6_PWR": "1k",
    "R4_PWR": "100.0",
    "C1_PWR": "22u",
    "R17_PWR": "220k",
    "R19_PWR": "10k",
    "R20_PWR": "1Meg",
    "C15_PWR": "0.1u",
    "R9_PWR": "470k",
    "R13_PWR": "1k",
    "R10_PWR": "4.7k",
    "C4_PWR": "22u",
    "R14_PWR": "47k",
    "C14_PWR": "22p",
    "R16_PWR": "4.7k",
    "C18_PWR": "0.1u",
    "R39_PWR": "1Meg",
    "R48_PWR": "470k",
    "C35_PWR": "0.01u",
    "R54_PWR": "1Meg",
    "R57_PWR": "1k",
    "C45_PWR": "22u",
    "R36_PWR": "100k",
    "C30_PWR": "0.047u",
    "R47_PWR": "470k",
    "C32_PWR": "22p",
    "R51_PWR": "10k",
    "R_PI_LOAD": "1Meg",
}
EXPECTED_POWER_AMP_SPICE_REFDES = {
    "R_SAG": "50.0",
    "C29_PRE1": "100u",
    "R37_PRE1": "470k",
    "R41_PRE1": "470.0",
    "C32_PRE1": "100u",
    "R44_PRE1": "4.7k",
    "C37_PRE1": "100u",
    "C39_PWR": "0.01u",
    "R21_PWR": "82k",
    "R22_PWR": "100k",
    "C24_PWR": "100p",
    "R38_PWR": "470.0",
    "R50_PWR": "1Meg",
    "R31_PWR": "1Meg",
    "R53_PWR": "10k",
    "R52_PWR": "4.7k",
    "C41_PWR": "0.1u",
    "C31_PWR": "0.022u",
    "R55_PWR": "220k",
    "R35_PWR": "4.7k",
    "C20_PWR": "0.022u",
    "R56_PWR": "220k",
    "R44_PWR": "4.7k",
    "R46_PWR": "1k",
    "R45_PWR": "1k",
    "R12_PWR": "1.0",
    "R_PRI1": "70.0",
    "R_PRI2": "70.0",
    "L_PRI1": "15.0",
    "L_PRI2": "15.0",
    "R_CORE": "100k",
    "R_SEC": "0.4",
    "R_LOAD": "8.0",
    "R25_PWR": "1Meg",
    "C22_PWR": "0.0068u",
    "R26_PWR": "100k",
    "C23_PWR": "1000p",
    "R42_PWR": "47k",
    "C43_PWR": "100u",
    "C42_PWR": "0.1u",
    "R41_PWR": "2.7k",
    "R34_PWR": "47k",
}


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return False


def validate_against_schema(data: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate JSON data against the subset of JSON Schema 2020-12 used in schema.json."""
    errors: list[str] = []
    expected_type = schema.get("type")
    if isinstance(expected_type, str) and not _matches_type(data, expected_type):
        return [f"{path}: expected type {expected_type}, got {type(data).__name__}"]

    if "enum" in schema and data not in schema["enum"]:
        errors.append(f"{path}: value {data!r} not in enum {schema['enum']}")

    if isinstance(data, str):
        if "minLength" in schema and len(data) < schema["minLength"]:
            errors.append(f"{path}: string length {len(data)} < minLength {schema['minLength']}")
        if "pattern" in schema and not re.match(schema["pattern"], data):
            errors.append(f"{path}: value {data!r} does not match pattern {schema['pattern']!r}")

    if isinstance(data, list):
        if "minItems" in schema and len(data) < schema["minItems"]:
            errors.append(f"{path}: array length {len(data)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(data) > schema["maxItems"]:
            errors.append(f"{path}: array length {len(data)} > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(data):
                errors.extend(validate_against_schema(item, item_schema, f"{path}[{idx}]"))

    if isinstance(data, dict):
        if "minProperties" in schema and len(data) < schema["minProperties"]:
            errors.append(f"{path}: object has {len(data)} properties < minProperties {schema['minProperties']}")
        for req in schema.get("required", []):
            if req not in data:
                errors.append(f"{path}: missing required key {req!r}")
        props = schema.get("properties", {})
        add_props = schema.get("additionalProperties", True)
        for key, val in data.items():
            key_path = f"{path}.{key}"
            if key in props:
                errors.extend(validate_against_schema(val, props[key], key_path))
            elif add_props is False:
                errors.append(f"{path}: unexpected additional property {key!r}")
            elif isinstance(add_props, dict):
                errors.extend(validate_against_schema(val, add_props, key_path))
    return errors


def validate_circuit(data: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """Run schema conformance, refdes uniqueness, provenance, switch, and net checks."""
    errors = validate_against_schema(data, schema)
    if errors:
        return errors

    sources: dict[str, dict[str, Any]] = {}
    for src in data["provenance"]["sources"]:
        sid = src["id"]
        if sid in sources:
            errors.append(f"provenance.sources: duplicate source id {sid!r}")
        sources[sid] = src

    seen_components: dict[tuple[str, str, str, str], int] = {}
    seen_bare_refdes: set[tuple[str, str, str]] = set()
    seen_subunit_refdes: set[tuple[str, str, str]] = set()
    comp_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    net_pins: dict[str, list[str]] = {}

    for idx, comp in enumerate(data["components"]):
        base_key = (comp["sheet"], comp["board"], comp["refdes"])
        sub = comp.get("sub_unit", "")
        full_key = (*base_key, sub)
        if sub:
            seen_subunit_refdes.add(base_key)
        else:
            seen_bare_refdes.add(base_key)
        if full_key in seen_components:
            errors.append(f"components[{idx}]: duplicate component identity {full_key}")
        seen_components[full_key] = idx
        comp_map[base_key] = comp

        src_id = comp["provenance"]["source_id"]
        if src_id not in sources:
            errors.append(f"components[{idx}] ({comp['refdes']}): unknown provenance source_id {src_id!r}")
        elif sources[src_id]["sheet_id"] != comp["sheet"]:
            errors.append(
                f"components[{idx}] ({comp['refdes']}): sheet {comp['sheet']!r} != source sheet_id {sources[src_id]['sheet_id']!r}"
            )

        for pin, net in comp["nets"].items():
            net_pins.setdefault(net, []).append(f"{comp['board']}:{comp['refdes']}.{pin}")

    for key in seen_bare_refdes & seen_subunit_refdes:
        errors.append(f"components: mixed bare and sub_unit entries for {key}")

    ext_terms = data["external_terminals"]
    for net, pins in sorted(net_pins.items()):
        is_nc = net == "NC" or net.startswith("NC_")
        if len(pins) < 2 and not is_nc and net not in ext_terms:
            errors.append(
                f"net {net!r}: floating single-pin net ({pins[0]}) not marked NC or declared in external_terminals"
            )

    for net in sorted(ext_terms):
        if net not in net_pins:
            errors.append(f"external_terminals.{net}: declared terminal is unused by any component")

    seen_switches: set[tuple[str, str, str]] = set()
    for idx, sw in enumerate(data["switch_truth_tables"]):
        sw_key = (sw["sheet"], sw["board"], sw["refdes"])
        if sw_key in seen_switches:
            errors.append(f"switch_truth_tables[{idx}]: duplicate switch table for {sw_key}")
        seen_switches.add(sw_key)
        comp = comp_map.get(sw_key)
        if comp is None:
            errors.append(f"switch_truth_tables[{idx}]: missing component {sw_key}")
            continue
        if comp["kind"] not in ("switch", "relay"):
            errors.append(f"switch_truth_tables[{idx}]: component {sw_key} has kind {comp['kind']!r}, expected switch/relay")
            continue
        for s_idx, state in enumerate(sw["states"]):
            for p_a, p_b in state["closed_pin_pairs"]:
                if p_a == p_b:
                    errors.append(f"switch_truth_tables[{idx}].states[{s_idx}]: self-short on pin {p_a!r}")
                for pin in (p_a, p_b):
                    if pin not in comp["nets"]:
                        errors.append(
                            f"switch_truth_tables[{idx}].states[{s_idx}]: pin {pin!r} missing from {sw['refdes']}.nets"
                        )

    for param_name, param in sorted(data.get("operating_point_parameters", {}).items()):
        node = param["node"]
        if node not in net_pins and node not in ext_terms:
            errors.append(f"operating_point_parameters.{param_name}: node {node!r} not in circuit nets")

    for param_name, param in sorted(data.get("uncertain_parameters", {}).items()):
        node = param.get("node")
        if node is not None and node not in net_pins and node not in ext_terms:
            errors.append(f"uncertain_parameters.{param_name}: node {node!r} not in circuit nets")

    resolutions = data.get("anomaly_resolutions")
    if resolutions is not None:
        has_pre2 = any(comp["board"] == "PRE2 PCB" for comp in data["components"])
        has_imp = any(comp["board"] == "IMP PCB" for comp in data["components"])
        has_fx_loop = any(comp["board"] == "POWER PCB" and comp["refdes"] == "V-3" for comp in data["components"])
        if has_pre2:
            required_anomalies = EXPECTED_WAVE3_ANOMALY_MODES
        elif has_imp:
            required_anomalies = EXPECTED_POWER_ANOMALY_MODES
        elif has_fx_loop:
            required_anomalies = EXPECTED_FX_LOOP_ANOMALY_MODES
        else:
            required_anomalies = EXPECTED_ANOMALY_MODES
        for key, expected_modes in required_anomalies.items():
            if key not in resolutions:
                errors.append(f"anomaly_resolutions: missing required entry {key!r}")
                continue
            entry = resolutions[key]
            comp_key = (entry["sheet"], entry["board"], entry["refdes"])
            comp = comp_map.get(comp_key)
            if comp is None:
                errors.append(f"anomaly_resolutions.{key}: missing component {comp_key}")
                continue
            modes = entry["modes"]
            if not expected_modes.issubset(modes):
                errors.append(
                    f"anomaly_resolutions.{key}: missing modes {sorted(expected_modes - set(modes))}"
                )
            if entry["default_audit_mode"] not in modes:
                errors.append(
                    f"anomaly_resolutions.{key}: default_audit_mode {entry['default_audit_mode']!r} not in modes"
                )
            for mode_name, mode_obj in modes.items():
                for p_a, p_b in mode_obj.get("closed_pin_pairs", []):
                    for pin in (p_a, p_b):
                        if pin not in comp["nets"]:
                            errors.append(
                                f"anomaly_resolutions.{key}.modes.{mode_name}: pin {pin!r} missing from {entry['refdes']}.nets"
                            )

    return errors


def validate_spice_netlist(text: str, label: str = "<spice>") -> list[str]:
    """Check presence and syntax structure of Wave 2 V1A and Wave 3 full-preamp SPICE netlists."""
    errors: list[str] = []
    lines = [raw.strip() for raw in text.splitlines()]
    if not any(lines) or not lines[0].startswith("*"):
        errors.append(f"{label}: expected SPICE title comment on first line")

    in_subckt = False
    in_control = False
    subckts_defined: set[str] = set()
    subckts_closed: set[str] = set()
    current_subckt = ""
    has_end = False
    inst_counts: dict[str, int] = {}
    elements: dict[str, str] = {}

    allowed_subckts = {"TRIODE_12AX7_KOREN", "OPAMP_NE5532", "PENTODE_6L6_KOREN"}

    for lineno, line in enumerate(lines, start=1):
        if not line or line.startswith("*"):
            continue
        if line.count("(") != line.count(")") or line.count("{") != line.count("}"):
            errors.append(f"{label}:{lineno}: unmatched delimiters in {line!r}")
        low = line.lower()
        if low.startswith(".subckt "):
            tokens = line.split()
            if len(tokens) < 5 or tokens[1] not in allowed_subckts:
                errors.append(f"{label}:{lineno}: invalid .subckt header {line!r}")
            else:
                current_subckt = tokens[1]
                subckts_defined.add(current_subckt)
            in_subckt = True
        elif low.startswith(".ends"):
            if not in_subckt:
                errors.append(f"{label}:{lineno}: .ends without matching .subckt")
            elif current_subckt:
                subckts_closed.add(current_subckt)
            in_subckt = False
            current_subckt = ""
        elif low == ".control":
            in_control = True
        elif low == ".endc":
            if not in_control:
                errors.append(f"{label}:{lineno}: .endc without matching .control")
            in_control = False
        elif low == ".end":
            has_end = True
        elif not in_subckt and not in_control and not low.startswith("."):
            tokens = line.split()
            ref = tokens[0]
            kind = ref[0].upper()
            if kind in ("R", "C", "L") and len(tokens) < 4:
                errors.append(f"{label}:{lineno}: malformed {kind} element {line!r}")
            elif kind == "G" and len(tokens) < 6:
                errors.append(f"{label}:{lineno}: malformed G VCCS element {line!r}")
            elif kind == "V" and len(tokens) < 4:
                errors.append(f"{label}:{lineno}: malformed V source {line!r}")
            elif kind == "X":
                if len(tokens) < 5 or tokens[-1] not in allowed_subckts:
                    errors.append(f"{label}:{lineno}: malformed X instance {line!r}")
                else:
                    inst_counts[tokens[-1]] = inst_counts.get(tokens[-1], 0) + 1
            if kind in ("R", "C", "L") and len(tokens) >= 4:
                elements[ref.upper()] = tokens[3]
            elif kind == "G" and len(tokens) >= 6:
                elements[ref.upper()] = tokens[5]

    if in_subckt:
        errors.append(f"{label}: unclosed .subckt block")
    if in_control:
        errors.append(f"{label}: unclosed .control block")
    if not has_end:
        errors.append(f"{label}: missing .end directive")

    is_power_amp = (
        "power_amp" in Path(label).name
        or "PENTODE_6L6_KOREN" in subckts_defined
        or "PENTODE_6L6_KOREN" in inst_counts
    )
    is_fx_loop = not is_power_amp and "fx_loop" in Path(label).name
    is_full_preamp = (
        not is_power_amp
        and not is_fx_loop
        and (
            "preamp_full" in Path(label).name
            or "OPAMP_NE5532" in subckts_defined
            or "OPAMP_NE5532" in inst_counts
        )
    )
    if "TRIODE_12AX7_KOREN" not in subckts_defined or "TRIODE_12AX7_KOREN" not in subckts_closed:
        errors.append(f"{label}: missing TRIODE_12AX7_KOREN subcircuit definition")

    if is_power_amp:
        if "PENTODE_6L6_KOREN" not in subckts_defined or "PENTODE_6L6_KOREN" not in subckts_closed:
            errors.append(f"{label}: missing PENTODE_6L6_KOREN subcircuit definition")
        if inst_counts.get("TRIODE_12AX7_KOREN", 0) < 2:
            errors.append(f"{label}: expected >= 2 TRIODE_12AX7_KOREN instances (XV4A, XV4B)")
        if inst_counts.get("PENTODE_6L6_KOREN", 0) < 2:
            errors.append(f"{label}: expected >= 2 PENTODE_6L6_KOREN instances (XV1, XV2)")
        expected_elements = EXPECTED_POWER_AMP_SPICE_REFDES
    elif is_fx_loop:
        if "OPAMP_NE5532" not in subckts_defined or "OPAMP_NE5532" not in subckts_closed:
            errors.append(f"{label}: missing OPAMP_NE5532 subcircuit definition")
        if inst_counts.get("TRIODE_12AX7_KOREN", 0) < 2:
            errors.append(f"{label}: expected >= 2 TRIODE_12AX7_KOREN instances (XV3A, XV3B)")
        if inst_counts.get("OPAMP_NE5532", 0) < 2:
            errors.append(f"{label}: expected >= 2 OPAMP_NE5532 instances (XU2A, XU2B)")
        expected_elements = EXPECTED_FX_LOOP_SPICE_REFDES
    elif is_full_preamp:
        if "OPAMP_NE5532" not in subckts_defined or "OPAMP_NE5532" not in subckts_closed:
            errors.append(f"{label}: missing OPAMP_NE5532 subcircuit definition")
        if inst_counts.get("TRIODE_12AX7_KOREN", 0) < 2:
            errors.append(f"{label}: expected >= 2 TRIODE_12AX7_KOREN instances (XV1A, XV1B)")
        if inst_counts.get("OPAMP_NE5532", 0) < 2:
            errors.append(f"{label}: expected >= 2 OPAMP_NE5532 instances (XIC1A, XIC1B)")
        expected_elements = EXPECTED_PREAMP_FULL_SPICE_REFDES
    else:
        if inst_counts.get("TRIODE_12AX7_KOREN", 0) < 1:
            errors.append(f"{label}: missing XV1A instantiation of TRIODE_12AX7_KOREN")
        expected_elements = EXPECTED_V1A_SPICE_REFDES

    for ref, expected_val in expected_elements.items():
        actual = elements.get(ref)
        if actual is None:
            errors.append(f"{label}: missing required schematic element {ref}")
        elif actual.lower() != expected_val.lower():
            errors.append(f"{label}: {ref} value {actual!r} != expected {expected_val!r}")

    return errors


def _self_test(schema: dict[str, Any], baseline: dict[str, Any]) -> None:
    assert not validate_circuit(baseline, schema), "baseline input_stage_v1.json failed self-test"

    bad_schema = copy.deepcopy(baseline)
    del bad_schema["provenance"]
    assert validate_circuit(bad_schema, schema), "schema check missed missing provenance"

    dup_refdes = copy.deepcopy(baseline)
    dup_refdes["components"].append(copy.deepcopy(dup_refdes["components"][1]))
    assert any("duplicate component" in e for e in validate_circuit(dup_refdes, schema)), "duplicate refdes check failed"

    bad_prov = copy.deepcopy(baseline)
    bad_prov["components"][0]["provenance"]["source_id"] = "UNKNOWN_SHEET"
    assert any("unknown provenance source_id" in e for e in validate_circuit(bad_prov, schema)), "provenance check failed"

    floating_net = copy.deepcopy(baseline)
    floating_net["components"][1]["nets"]["1"] = "UNDECLARED_DANGLING_NET"
    assert any("floating single-pin net" in e for e in validate_circuit(floating_net, schema)), "floating net check failed"

    bad_sw = copy.deepcopy(baseline)
    bad_sw["switch_truth_tables"][0]["states"][0]["closed_pin_pairs"] = [["1", "NO_SUCH_PIN"]]
    assert any("missing from" in e for e in validate_circuit(bad_sw, schema)), "switch pin check failed"

    bad_op = copy.deepcopy(baseline)
    bad_op["operating_point_parameters"] = {
        "B_PLUS_MAIN": {
            "value": 325.0,
            "unit": "V",
            "node": "MISSING_RAIL",
            "classification": "supply_operating_point_parameter",
            "source_basis": "test",
            "notes": "test",
        }
    }
    assert any("not in circuit nets" in e for e in validate_circuit(bad_op, schema)), "operating point node check failed"

    bad_anom = copy.deepcopy(baseline)
    bad_anom["anomaly_resolutions"] = {
        "C7_shunt": {
            "sheet": "TWEAKER40-PRE",
            "board": "PRE1 PCB",
            "refdes": "C999",
            "description": "test",
            "default_audit_mode": "omitted_np",
            "modes": {
                "schematic_literal": {"summary": "a", "electrical_effect": "b"},
                "omitted_np": {"summary": "c", "electrical_effect": "d"},
            },
        }
    }
    assert any("missing component" in e for e in validate_circuit(bad_anom, schema)), "anomaly refdes check failed"

    assert any("missing .end" in e for e in validate_spice_netlist("* title\n.subckt TRIODE_12AX7_KOREN P G K\n.ends\n")), "spice .end check failed"
    assert any("OPAMP_NE5532" in e for e in validate_spice_netlist("* title\n.subckt TRIODE_12AX7_KOREN P G K\n.ends\n.end\n", "preamp_full_test.cir")), "full preamp opamp subckt check failed"
    assert any("OPAMP_NE5532" in e for e in validate_spice_netlist("* title\n.subckt TRIODE_12AX7_KOREN P G K\n.ends\n.end\n", "fx_loop_test.cir")), "fx loop opamp subckt check failed"
    assert any("PENTODE_6L6_KOREN" in e for e in validate_spice_netlist("* title\n.subckt TRIODE_12AX7_KOREN P G K\n.ends\n.end\n", "power_amp_test.cir")), "power amp pentode subckt check failed"


def main(argv: list[str]) -> int:
    schema = json.loads(DEFAULT_SCHEMA.read_text(encoding="utf-8"))
    if argv[1:]:
        targets = [Path(arg) for arg in argv[1:]]
        json_targets = [p for p in targets if p.suffix != ".cir"]
        spice_targets = [p for p in targets if p.suffix == ".cir"]
    else:
        json_targets = [DEFAULT_DATA, DEFAULT_AUDIT, DEFAULT_PREAMP_FULL, DEFAULT_POWER_AMP, DEFAULT_FX_LOOP]
        spice_targets = list(DEFAULT_SPICE)

    baseline = json.loads(DEFAULT_DATA.read_text(encoding="utf-8"))
    _self_test(schema, baseline)

    all_ok = True
    for target in json_targets:
        data = json.loads(target.read_text(encoding="utf-8"))
        errors = validate_circuit(data, schema)
        if errors:
            all_ok = False
            print(f"FAIL {target}:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
        else:
            extra = f", {len(data['anomaly_resolutions'])} anomaly resolutions" if "anomaly_resolutions" in data else ""
            print(
                f"PASS {target}: {len(data['components'])} components, "
                f"{len(data['switch_truth_tables'])} switch/relay truth tables, "
                f"{len(data['external_terminals'])} declared boundary/NC terminals{extra}."
            )

    for spice_path in spice_targets:
        if not spice_path.is_file():
            all_ok = False
            print(f"FAIL {spice_path}: missing SPICE netlist", file=sys.stderr)
            continue
        errors = validate_spice_netlist(spice_path.read_text(encoding="utf-8"), str(spice_path))
        if errors:
            all_ok = False
            print(f"FAIL {spice_path}:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
        else:
            if "power_amp" in spice_path.name:
                kind_msg = f"TRIODE_12AX7_KOREN + PENTODE_6L6_KOREN + {len(EXPECTED_POWER_AMP_SPICE_REFDES)} schematic elements"
            elif "fx_loop" in spice_path.name:
                kind_msg = f"TRIODE_12AX7_KOREN + OPAMP_NE5532 + {len(EXPECTED_FX_LOOP_SPICE_REFDES)} schematic elements"
            elif "preamp_full" in spice_path.name:
                kind_msg = f"TRIODE_12AX7_KOREN + OPAMP_NE5532 + {len(EXPECTED_PREAMP_FULL_SPICE_REFDES)} schematic elements"
            else:
                kind_msg = f"TRIODE_12AX7_KOREN + {len(EXPECTED_V1A_SPICE_REFDES)} schematic elements"
            print(f"PASS {spice_path}: {kind_msg} syntax OK.")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
