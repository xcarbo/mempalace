"""``mempalace wing-move export|import|verify|retire``: move drawers between palaces.

The logic lives in :mod:`mempalace.wing_move`. Every subcommand prints counts,
set names and drawer ids, never drawer text.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_EPILOG = """\
export   source palace, read-only. Writes rows.jsonl + manifest.json (+ kg.jsonl).
import   target palace. Adds absent rows only; refuses an id with other text and a
         row whose parent drawer already holds other rows. Short batches under
         the palace lock. --dry-run counts without writing.
verify   target palace, read-only. same / missing / different per set; exit 0
         only when every row of every 'import' and 'backup' set is the same
         (an export with neither kind of set never passes).
retire   source palace. Removes a wing; dry-run unless --yes, and --yes needs a
         backup export (export --whole-wing) that matches the wing as it is now.
"""


def register(sub):
    p = sub.add_parser(
        "wing-move",
        help="Move a wing's drawers to another palace: export, import, verify, retire",
        description=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    action = p.add_subparsers(dest="wing_move_action")

    p_exp = action.add_parser(
        "export", help="Write selected rows verbatim to a directory (read-only)"
    )
    src = p_exp.add_mutually_exclusive_group(required=True)
    src.add_argument("--select", help="TSV: id [set [disposition]] per line")
    src.add_argument(
        "--whole-wing",
        action="store_true",
        help="Every row of --wing, as set 'backup' (the retire backup)",
    )
    p_exp.add_argument("--out", required=True, help="New directory for the export")
    p_exp.add_argument("--wing", default=None, help="Refuse rows from any other wing")
    p_exp.add_argument(
        "--expected-sha", default=None, help="TSV with id and sha256 columns to check against"
    )
    p_exp.add_argument(
        "--kg", default=None, help="Knowledge graph to read triples from (default: the palace's)"
    )
    p_exp.add_argument("--no-kg", action="store_true", help="Do not export knowledge-graph triples")
    p_exp.add_argument(
        "--stitch",
        action="append",
        default=[],
        help="Also write each logical drawer of this set as one stitched text file (repeatable)",
    )
    p_exp.add_argument(
        "--presence",
        default=None,
        help="TSV id<TAB>expect (same|fcore-newer|text-anywhere): rows that do not move because the "
        "target should already hold them; only ids and sha256 are written, for verify",
    )
    p_exp.add_argument("--json", action="store_true", help="Print the manifest as JSON")

    p_imp = action.add_parser("import", help="Add an export's absent rows to this palace")
    p_imp.add_argument("export_dir")
    p_imp.add_argument("--dry-run", action="store_true", help="Classify and count, write nothing")
    p_imp.add_argument(
        "--sets",
        default=None,
        help="Comma list of sets to import (default: every set whose disposition is 'import')",
    )
    p_imp.add_argument("--batch", type=int, default=200, help="Rows per locked batch (default 200)")
    p_imp.add_argument(
        "--pause", type=float, default=0.25, help="Seconds between batches (default 0.25)"
    )
    p_imp.add_argument(
        "--levels",
        default=None,
        help="Access rules when levels are on: transcript=owners,curated=team,room:<r>=..,set:<s>=..",
    )
    p_imp.add_argument(
        "--reembed", action="store_true", help="Embed here instead of using the shipped vectors"
    )
    p_imp.add_argument("--no-kg", action="store_true", help="Do not add the exported triples")
    p_imp.add_argument(
        "--kg", default=None, help="Knowledge graph to add triples to (default: the palace's)"
    )
    p_imp.add_argument(
        "--report-dir", default=None, help="Where refused-*.jsonl goes (default: the export dir)"
    )
    p_imp.add_argument("--json", action="store_true", help="Print the report as JSON")

    p_ver = action.add_parser("verify", help="Compare an export with this palace (read-only)")
    p_ver.add_argument("export_dir")
    p_ver.add_argument(
        "--problems-file", default=None, help="Write every missing/different id here"
    )
    p_ver.add_argument("--json", action="store_true", help="Print the report as JSON")

    p_rw = action.add_parser(
        "rewing", help="Move listed rows out of a wing into an existing one (dry-run unless --yes)"
    )
    p_rw.add_argument("--wing", required=True, help="The wing the rows are in now")
    p_rw.add_argument("--to", required=True, help="An existing wing (never created)")
    p_rw.add_argument("--ids-file", required=True, help="TSV, first column id")
    p_rw.add_argument("--yes", action="store_true", help="Move for real")
    p_rw.add_argument("--batch", type=int, default=500)
    p_rw.add_argument("--pause", type=float, default=0.25)
    p_rw.add_argument("--kg", default=None)
    p_rw.add_argument("--pins", default=None)
    p_rw.add_argument("--json", action="store_true")

    p_ret = action.add_parser("retire", help="Remove a wing (dry-run unless --yes)")
    p_ret.add_argument("--wing", required=True)
    p_ret.add_argument("--backup", required=True, help="The export --whole-wing directory")
    p_ret.add_argument("--yes", action="store_true", help="Delete for real")
    p_ret.add_argument("--batch", type=int, default=500)
    p_ret.add_argument("--pause", type=float, default=0.25)
    p_ret.add_argument("--kg", default=None)
    p_ret.add_argument(
        "--pins",
        default=None,
        help="pinned-drawers.json to check (default: the palace's hooks dir)",
    )
    p_ret.add_argument(
        "--pins-ok",
        action="store_true",
        help="Delete although pins name the wing (the pin file is shared; the ids live on the other palace)",
    )
    p_ret.add_argument("--json", action="store_true")
    return p


def _palace_path(args) -> str:
    from .config import MempalaceConfig

    if getattr(args, "palace", None):
        return os.path.abspath(os.path.expanduser(args.palace))
    return MempalaceConfig().palace_path


def _kg_path(args, palace: str) -> str:
    """``--kg``, else the palace's own KG when ``--palace`` is given (as the MCP
    server resolves it), else the default ``~/.mempalace`` one."""
    from .knowledge_graph import DEFAULT_KG_PATH

    if getattr(args, "kg", None):
        return os.path.abspath(os.path.expanduser(args.kg))
    if getattr(args, "palace", None):
        return os.path.join(palace, "knowledge_graph.sqlite3")
    return DEFAULT_KG_PATH


def _say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def cmd_wing_move(args) -> None:
    from . import wing_move as wm

    action = getattr(args, "wing_move_action", None)
    if action is None:
        print(
            "usage: mempalace wing-move {export,import,verify,rewing,retire} ...", file=sys.stderr
        )
        sys.exit(2)
    palace = _palace_path(args)
    try:
        if action == "export":
            _export(args, palace, wm)
        elif action == "import":
            _import(args, palace, wm)
        elif action == "verify":
            _verify(args, palace, wm)
        elif action == "retire":
            _retire(args, palace, wm)
        elif action == "rewing":
            _rewing(args, palace, wm)
    except wm.WingMoveError as exc:
        print(f"mempalace wing-move {action}: {exc}", file=sys.stderr)
        sys.exit(2)


def _export(args, palace, wm) -> None:
    if args.whole_wing:
        if not args.wing:
            raise wm.WingMoveError("--whole-wing needs --wing")
        _, inner = wm._open_inner(palace, read_only=True)
        ids = sorted(wm._wing_rows(inner, args.wing, []))
        selection = [(i, "backup", "backup") for i in ids]
    else:
        selection = wm.read_selection(args.select)
    expected = wm.read_expected_sha(args.expected_sha) if args.expected_sha else None
    kg = None if args.no_kg else _kg_path(args, palace)
    manifest = wm.export_rows(
        palace,
        selection,
        args.out,
        wing=args.wing,
        expected_sha=expected,
        kg_path=kg,
        stitch_sets=args.stitch,
        presence=_read_presence(args.presence, wm) if args.presence else None,
        progress=_say,
    )
    if args.json:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return
    print(f"exported {manifest['rows']} rows -> {args.out}")
    print(f"embedder: {manifest['embedder']['model_name']}/{manifest['embedder']['dimension']}")
    for name, info in manifest["sets"].items():
        print(f"  set {name:<18} {info['rows']:>7}  ({info['disposition']})")
    print("by room:", json.dumps(manifest["by_room"]))
    print("by ingest_mode:", json.dumps(manifest["by_ingest_mode"]))
    sc = manifest["sha_check"]
    if sc["expected_given"]:
        print(
            f"sha check: rows checked {sc['checked']}, mismatches {sc['mismatches']}, "
            f"not in expected list {sc['not_in_expected']}"
        )
    print(f"kg: {manifest['kg']['triples']} triples, {manifest['kg']['entities']} entities")
    if manifest["presence"]["rows"]:
        print(f"presence (ids + sha only): {manifest['presence']['by_expect']}")
    for info in manifest["stitched"].values():
        print(f"stitched: {info['file']} ({info['chunks']} chunks)")


def _import(args, palace, wm) -> None:
    sets = [s.strip() for s in args.sets.split(",") if s.strip()] if args.sets else None
    report = wm.import_rows(
        palace,
        args.export_dir,
        dry_run=args.dry_run,
        sets=sets,
        batch_rows=args.batch,
        pause_s=args.pause,
        level_spec=args.levels,
        reembed=args.reembed,
        import_kg=not args.no_kg,
        kg_path=_kg_path(args, palace),
        report_dir=args.report_dir,
        progress=_say,
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return
    head = "DRY RUN, nothing written" if report["dry_run"] else f"written {report['written']}"
    print(f"import into {report['palace']}: {head}, batches {report['batches']}")
    for name, counts in report["by_set"].items():
        parts = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        print(f"  set {name:<18} {parts}")
    print("totals:", json.dumps(report["totals"], sort_keys=True))
    lv = report["levels"]
    if lv["active"]:
        if report["dry_run"]:
            print(f"levels on: rules {lv['rules']}; new rows by rule {lv['planned_by_rule']}")
        else:
            print(f"levels on: rules {lv['rules']}; new rows as stamped {lv['new_by_level']}")
    else:
        print("levels off: rows keep their metadata as exported")
    print("kg:", json.dumps(report["kg"], sort_keys=True))
    if report.get("refused_file"):
        print(f"refused {report['refused']}: listed in {report['refused_file']}")


def _verify(args, palace, wm) -> None:
    report = wm.verify_rows(palace, args.export_dir)
    if args.problems_file:
        with open(args.problems_file, "w", encoding="utf-8") as f:
            for name, lines in sorted(report["problems"].items()):
                for line in lines:
                    f.write(f"{name}\t{line}\n")
    if args.json:
        print(json.dumps({k: v for k, v in report.items() if k != "problems"}, indent=2))
    else:
        print(f"verify {report['export']} against {report['palace']}")
        for name, info in report["sets"].items():
            print(
                f"  set {name:<18} same {info['same']:>7}  missing {info['missing']:>7}  "
                f"different {info['different']:>5}  ({info['disposition']})"
                + (
                    f"  [same text: metadata differs {info['metadata_differs']}, "
                    f"vector differs {info['vector_differs']}]"
                    if info["metadata_differs"] or info["vector_differs"]
                    else ""
                )
            )
        gate = report["gate"]
        verdict = "PASS" if gate["pass"] else "FAIL"
        if not gate["sets"]:
            print("gate: this export has no import or backup set, nothing to pass -> FAIL")
        print(
            f"gate ({', '.join(gate['sets'])}): missing {gate['missing']}, "
            f"different {gate['different']} -> {verdict}"
        )
    sys.exit(0 if report["gate"]["pass"] else 1)


def _retire(args, palace, wm) -> None:
    report = wm.retire_wing(
        palace,
        args.wing,
        args.backup,
        yes=args.yes,
        batch_rows=args.batch,
        pause_s=args.pause,
        kg_path=_kg_path(args, palace),
        pins_path=args.pins,
        pins_ok=args.pins_ok,
        progress=_say,
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return
    head = "DRY RUN, nothing deleted" if report["dry_run"] else f"deleted {report['deleted']}"
    print(f"retire wing {report['wing']} in {report['palace']}: {head}")
    print(
        f"  drawers {report['drawers']} (their FTS rows go with them), "
        f"closets in wing {report['closets_in_wing']}"
    )
    print("  by room:", json.dumps(report["by_room"]))
    print("  by ingest_mode:", json.dumps(report["by_ingest_mode"]))
    print(
        f"  kg triples naming these drawers {report['kg_triples_naming_rows']}, "
        f"naming wing_{report['wing']} {report['kg_triples_naming_wing']} (left in place)"
    )
    print(f"  pins naming the wing or its drawers: {len(report['pins'])}")
    for pin in report["pins"]:
        print(f"    {pin}")
    print(f"  tunnels.json lines naming the wing: {report['tunnels_json_lines_naming_wing']}")
    b = report["backup"]
    print(
        f"  backup {b['dir']}: {b['rows']} rows; live rows not in it {b['not_in_backup']}, "
        f"text changed since {b['text_changed_since_backup']}, in backup but gone {b['in_backup_not_live']} "
        f"-> {'covers the wing' if b['covers_wing'] else 'DOES NOT cover the wing'}"
    )


def _read_presence(path: str, wm) -> list[tuple[str, str]]:
    """id<TAB>expect per line; ``#`` lines and a first ``id`` header skipped; ids once."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    first = True
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\r\n")
            if not line.strip() or line.startswith("#"):
                continue
            cols = [c.strip() for c in line.split("\t")]
            if first and cols[0] == "id":
                first = False
                continue
            first = False
            if len(cols) < 2 or not cols[0] or not cols[1]:
                raise wm.WingMoveError(f"{path}:{lineno}: want id<TAB>expect")
            if cols[0] in seen:
                raise wm.WingMoveError(f"{path}:{lineno}: id {cols[0]} listed twice")
            seen.add(cols[0])
            out.append((cols[0], cols[1]))
    return out


def _rewing(args, palace, wm) -> None:
    ids = [i for i, _, _ in wm.read_selection(args.ids_file)]
    report = wm.rewing_rows(
        palace,
        args.wing,
        args.to,
        ids,
        yes=args.yes,
        batch_rows=args.batch,
        pause_s=args.pause,
        kg_path=_kg_path(args, palace),
        pins_path=args.pins,
        progress=_say,
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return
    head = "DRY RUN, nothing moved" if report["dry_run"] else f"moved {report['moved']}"
    print(f"rewing {report['from']} -> {report['to']} in {report['palace']}: {head}")
    print(
        f"  rows {report['rows']} (already in {report['to']}: {report['already_moved']}); "
        f"sessions {report['sessions']}, chunked drawers {report['chunked_drawers']}"
    )
    print("  by room:", json.dumps(report["by_room"]))
    print("  by ingest_mode:", json.dumps(report["by_ingest_mode"]))
    print(
        f"  kg triples naming these rows {report['kg_triples_naming_rows']}, "
        f"of them belongs_to wing_{report['from']}: {report['kg_belongs_to_old_wing']} (left in place)"
    )
    print(
        f"  closets indexing these sources: {report['closets_for_these_sources']}; "
        f"moved sessions whose file is still on disk: {report['sessions_still_on_disk']} "
        "(a change to one is re-mined into the wing its path derives; block that first)"
    )
    print(f"  pins naming these rows: {len(report['pins'])}")
    for pin in report["pins"]:
        print(f"    {pin}")
