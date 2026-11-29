#!/usr/bin/env python3
"""Inspect untrusted Hengzhou road data without invoking pickle deserialization.

This is a deliberately small pickle opcode interpreter. GLOBAL names are inert
symbols; REDUCE/BUILD are interpreted as validated numeric-array data schemas.
No imported class or function is ever obtained from a pickle-provided name.
Unknown opcodes, constructors, states, object dtypes and cycles fail closed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import pickletools
import re

import numpy as np

MAX_BYTES = 64 * 1024 * 1024
MAX_OPS = 5_000_000
ALLOWED = {('numpy', 'ndarray'), ('numpy', 'dtype')}
for module in ('numpy.core.multiarray', 'numpy._core.multiarray'):
    ALLOWED.add((module, '_reconstruct'))
    ALLOWED.add((module, 'scalar'))
for module in ('numpy.core.numeric', 'numpy._core.numeric'):
    ALLOWED.add((module, '_frombuffer'))


class Rejected(ValueError):
    """Input is outside the strictly supported data subset."""


@dataclass(frozen=True)
class Symbol:
    module: str
    name: str


@dataclass
class DType:
    value: np.dtype


@dataclass
class Array:
    value: np.ndarray | None = None


def require(ok, message):
    if not ok:
        raise Rejected(message)


def numeric_dtype(spec):
    require(type(spec) is str and re.fullmatch(r'[<>=|]?[biufc][1248]|[<>=|]?c16', spec),
            'unsupported dtype specification')
    dt = np.dtype(spec)
    require(not dt.hasobject and dt.fields is None and dt.kind in 'biufc', 'non-numeric dtype')
    return dt


def make_array(raw, dtype, shape, order):
    require(type(raw) is bytes and isinstance(dtype, DType), 'array requires bytes and numeric dtype')
    require(type(shape) is tuple and len(shape) <= 4 and
            all(type(n) is int and 0 <= n <= MAX_BYTES for n in shape), 'invalid array shape')
    require(order in ('C', 'F'), 'invalid array order')
    size = math.prod(shape) * dtype.value.itemsize
    require(size <= MAX_BYTES and size == len(raw), 'array shape/byte length mismatch')
    return np.frombuffer(raw, dtype=dtype.value).reshape(shape, order=order)


def decode(data):
    """Return plain containers and numeric arrays; never call pickle.load(s)."""
    require(len(data) <= MAX_BYTES, 'input exceeds byte limit')
    stack, memo, globals_seen = [], {}, set()
    marker = object()
    allocated = 0

    def items():
        found = len(stack) - 1
        while found >= 0 and stack[found] is not marker:
            found -= 1
        require(found >= 0, 'missing MARK')
        result = stack[found + 1:]
        del stack[found:]
        return result

    def symbol(module, name):
        require(type(module) is str and type(name) is str, 'GLOBAL names must be strings')
        globals_seen.add(module + '.' + name)
        require((module, name) in ALLOWED, 'forbidden GLOBAL: ' + module + '.' + name)
        return Symbol(module, name)

    stopped = False
    try:
        for count, (op, arg, pos) in enumerate(pickletools.genops(data), 1):
            require(count <= MAX_OPS and len(stack) <= 100_000, 'opcode/stack limit')
            name = op.name
            if name in ('PROTO', 'FRAME'):
                if name == 'PROTO':
                    require(arg in (2, 3, 4, 5), 'unsupported protocol')
            elif name == 'MARK': stack.append(marker)
            elif name == 'NONE': stack.append(None)
            elif name == 'NEWTRUE': stack.append(True)
            elif name == 'NEWFALSE': stack.append(False)
            elif name in ('BININT', 'BININT1', 'BININT2', 'LONG1', 'LONG4', 'BINFLOAT',
                          'SHORT_BINUNICODE', 'BINUNICODE', 'BINUNICODE8',
                          'SHORT_BINBYTES', 'BINBYTES', 'BINBYTES8'):
                stack.append(arg)
            elif name == 'BYTEARRAY8': stack.append(bytes(arg))
            elif name == 'EMPTY_DICT': stack.append({})
            elif name == 'EMPTY_LIST': stack.append([])
            elif name == 'EMPTY_TUPLE': stack.append(())
            elif name == 'TUPLE': stack.append(tuple(items()))
            elif name in ('TUPLE1', 'TUPLE2', 'TUPLE3'):
                n = int(name[-1]); require(len(stack) >= n, 'tuple underflow')
                value = tuple(stack[-n:]); del stack[-n:]; stack.append(value)
            elif name == 'APPEND':
                value = stack.pop(); require(type(stack[-1]) is list, 'APPEND target'); stack[-1].append(value)
            elif name == 'APPENDS':
                value = items(); require(type(stack[-1]) is list, 'APPENDS target'); stack[-1].extend(value)
            elif name in ('SETITEM', 'SETITEMS'):
                value = items() if name == 'SETITEMS' else [stack.pop(-2), stack.pop()]
                require(type(stack[-1]) is dict and len(value) % 2 == 0, 'invalid dictionary')
                for k, v in zip(value[::2], value[1::2]):
                    require(type(k) in (str, int), 'unsupported dictionary key')
                    require(k not in stack[-1], 'duplicate dictionary key')
                    stack[-1][k] = v
            elif name in ('MEMOIZE', 'BINPUT', 'LONG_BINPUT'):
                index = len(memo) if name == 'MEMOIZE' else arg
                require(index not in memo and len(memo) < 1_000_000, 'invalid memo insertion')
                memo[index] = stack[-1]
            elif name in ('BINGET', 'LONG_BINGET'): stack.append(memo[arg])
            elif name == 'GLOBAL': stack.append(symbol(*arg.split(' ')))
            elif name == 'STACK_GLOBAL':
                field = stack.pop(); module = stack.pop(); stack.append(symbol(module, field))
            elif name == 'REDUCE':
                args = stack.pop(); function = stack.pop()
                require(type(function) is Symbol and type(args) is tuple, 'REDUCE requires allowlisted symbol')
                if function.name == 'dtype':
                    require(len(args) == 3 and args[1:] == (False, True), 'invalid dtype args')
                    result = DType(numeric_dtype(args[0]))
                elif function.name == '_reconstruct':
                    require(args == (Symbol('numpy', 'ndarray'), (0,), b'b'), 'invalid reconstruct args')
                    result = Array()
                elif function.name == '_frombuffer':
                    require(len(args) == 4, 'invalid frombuffer args')
                    result = Array(make_array(*args))
                    allocated += result.value.nbytes
                elif function.name == 'scalar':
                    require(len(args) == 2, 'invalid scalar args')
                    result = make_array(args[1], args[0], (), 'C').item()
                else:
                    raise Rejected('forbidden REDUCE target: ' + function.name)
                stack.append(result)
            elif name == 'BUILD':
                state = stack.pop(); target = stack[-1]
                require(type(state) is tuple, 'BUILD state must be tuple')
                if type(target) is DType:
                    require(len(state) == 8 and state[0] == 3 and state[1] in ('<', '>', '=', '|')
                            and state[2:] == (None, None, None, -1, -1, 0), 'unsupported dtype state')
                    target.value = target.value.newbyteorder(state[1])
                elif type(target) is Array:
                    require(target.value is None and len(state) == 5 and state[0] == 1
                            and type(state[3]) is bool, 'unsupported ndarray state')
                    target.value = make_array(state[4], state[2], state[1], 'F' if state[3] else 'C')
                    allocated += target.value.nbytes
                else:
                    raise Rejected('forbidden BUILD target')
            elif name == 'STOP':
                require(len(stack) == 1 and pos == len(data) - 1, 'invalid STOP or trailing bytes')
                stopped = True
                break
            else:
                raise Rejected('unsupported opcode: ' + name)
            require(allocated <= MAX_BYTES, 'decoded array byte budget exceeded')
    except Rejected:
        raise
    except (ValueError, TypeError, IndexError, KeyError, OverflowError) as exc:
        raise Rejected('malformed pickle: ' + str(exc)) from exc
    require(stopped, 'missing STOP')

    unwrap_visits = 0

    def unwrap(value, active, depth=0):
        nonlocal unwrap_visits
        unwrap_visits += 1
        require(unwrap_visits <= MAX_OPS, 'expanded container budget exceeded')
        require(depth <= 64, 'container nesting limit')
        if type(value) is Array:
            require(value.value is not None, 'unbuilt array')
            return value.value
        if type(value) in (list, tuple, dict):
            ident = id(value); require(ident not in active, 'cyclic container')
            active.add(ident)
            try:
                if type(value) is dict:
                    return {k: unwrap(v, active, depth + 1) for k, v in value.items()}
                values = [unwrap(v, active, depth + 1) for v in value]
                return tuple(values) if type(value) is tuple else values
            finally:
                active.remove(ident)
        require(type(value) in (str, bytes, int, float, bool, complex, type(None)), 'unfinished symbolic object')
        return value
    return unwrap(stack[0], set()), sorted(globals_seen)


def static_report(data):
    counts = Counter()
    try:
        for i, (op, arg, pos) in enumerate(pickletools.genops(data), 1):
            require(i <= MAX_OPS, 'opcode limit')
            counts[op.name] += 1
        return {'opcode_counts': dict(counts)}
    except (ValueError, Rejected) as exc:
        return {'opcode_counts': dict(counts), 'static_error': str(exc)}


def describe(value, depth=0):
    if isinstance(value, np.ndarray):
        return {'type': 'ndarray', 'shape': list(value.shape), 'dtype': str(value.dtype),
                'sample': value.reshape(-1)[:8].tolist()}
    if type(value) is dict:
        return {str(k): describe(v, depth + 1) for k, v in value.items()} if depth < 3 else {'type': 'dict', 'length': len(value)}
    if type(value) in (list, tuple):
        return {'type': type(value).__name__, 'length': len(value),
                'first': [describe(v, depth + 1) for v in value[:2]] if depth < 3 else []}
    if type(value) is bytes:
        return {'type': 'bytes', 'length': len(value)}
    if type(value) is complex:
        return {'type': 'complex', 'real': value.real, 'imag': value.imag}
    return value


def extract_graph(value, grid, output):
    """Validate the observed schema, preserving ambiguous attributes by index."""
    require(type(value) is dict and set(value) == {'nodes', 'edges'}, 'unknown graph keys')
    nodes, edges = value['nodes'], value['edges']
    require(isinstance(nodes, np.ndarray) and nodes.ndim == 2 and nodes.shape[1] == 2
            and nodes.dtype.kind in 'fiu' and len(nodes) > 0, 'invalid nodes')
    require(np.isfinite(nodes).all(), 'nonfinite node coordinates')
    require(type(edges) is list and len(edges) > 0, 'invalid edges')
    for e in edges:
        require(type(e) is tuple and len(e) == 8, 'unknown edge tuple')
        require(all(type(x) is int and 0 <= x < len(nodes) for x in e[:2]), 'invalid edge endpoint')
        require(all(type(x) is float and math.isfinite(x) for x in e[2:4]), 'invalid edge numeric fields')
        require(type(e[4]) is str and type(e[5]) is bool, 'invalid edge labels')
        require(all(isinstance(x, np.ndarray) and x.ndim == 1 and x.dtype.kind in 'iu' for x in e[6:]),
                'invalid sampling arrays')
        require(len(e[6]) == len(e[7]), 'sampling array length mismatch')
    uv = np.asarray([e[:2] for e in edges], dtype=np.int64)
    attrs = np.asarray([e[2:4] for e in edges], dtype=np.float64)
    flags = np.asarray([e[5] for e in edges], dtype=bool)
    offsets = np.concatenate(([0], np.cumsum([len(e[6]) for e in edges], dtype=np.int64)))
    rows = np.concatenate([e[6] for e in edges]).astype(np.int64)
    cols = np.concatenate([e[7] for e in edges]).astype(np.int64)
    require(set(grid) >= {'crs', 'x0', 'x1', 'y0', 'y1', 'W', 'H'}, 'incomplete grid')
    require(type(grid['W']) is int and type(grid['H']) is int and grid['W'] > 0 and grid['H'] > 0,
            'invalid grid dimensions')
    dx, dy = (grid['x1'] - grid['x0']) / grid['W'], (grid['y1'] - grid['y0']) / grid['H']
    require(dx > 0 and dy > 0 and math.isfinite(dx + dy), 'invalid grid extent')
    node_cols = np.floor((nodes[:, 0] - grid['x0']) / dx).astype(np.int64)
    node_rows = np.floor((grid['y1'] - nodes[:, 1]) / dy).astype(np.int64)
    empty = sum(len(e[6]) == 0 for e in edges)
    start_matches = end_matches = endpoint_pairs = 0
    endpoint_max_error = 0
    repeated_in_edges = 0
    endpoint_errors = Counter()
    endpoint_groups = {f'{side}_{location}': Counter() for side in ('start', 'end')
                       for location in ('inside_grid', 'outside_grid')}
    node_inside = ((nodes[:, 0] >= grid['x0']) & (nodes[:, 0] < grid['x1']) &
                   (nodes[:, 1] > grid['y0']) & (nodes[:, 1] <= grid['y1']))
    large_error_edges = []
    for edge_id, e in enumerate(edges):
        rr, cc = e[6], e[7]
        repeated_in_edges += len(rr) - len(set(zip(rr.tolist(), cc.tolist())))
        if len(rr):
            endpoint_pairs += 1
            errors = [abs(int(rr[0]) - int(node_rows[e[0]])), abs(int(cc[0]) - int(node_cols[e[0]])),
                      abs(int(rr[-1]) - int(node_rows[e[1]])), abs(int(cc[-1]) - int(node_cols[e[1]]))]
            endpoint_max_error = max(endpoint_max_error, *errors)
            endpoint_errors[max(errors)] += 1
            for side, node_id, error in (('start', e[0], max(errors[:2])), ('end', e[1], max(errors[2:]))):
                location = 'inside_grid' if node_inside[node_id] else 'outside_grid'
                endpoint_groups[f'{side}_{location}'][error] += 1
            if max(errors) > 1:
                large_error_edges.append(edge_id)
            start_matches += errors[:2] == [0, 0]
            end_matches += errors[2:] == [0, 0]
    chord = np.linalg.norm(nodes[uv[:, 1]] - nodes[uv[:, 0]], axis=1)
    length_error = np.abs(attrs[:, 0] - chord)
    summary = {
        'counts': {'nodes': len(nodes), 'edges': len(edges), 'sample_pixels': len(rows),
                   'empty_sample_edges': empty, 'unique_sample_pixels': len(set(zip(rows.tolist(), cols.tolist())))},
        'duplicates': {'node_coordinate_rows': len(nodes) - len(np.unique(nodes, axis=0)),
                       'ordered_endpoint_pairs': len(uv) - len(np.unique(uv, axis=0)),
                       'unordered_endpoint_pairs': len(uv) - len(np.unique(np.sort(uv, axis=1), axis=0)),
                       'repeated_sample_pixels_within_edges': repeated_in_edges},
        'checks': {'invalid_endpoint_indices': 0, 'self_loops': int(np.sum(uv[:, 0] == uv[:, 1])),
                   'node_xy_outside_grid': int(np.sum((nodes[:, 0] < grid['x0']) | (nodes[:, 0] >= grid['x1']) |
                                                     (nodes[:, 1] <= grid['y0']) | (nodes[:, 1] > grid['y1']))),
                   'sample_pixels_outside_grid': int(np.sum((rows < 0) | (rows >= grid['H']) | (cols < 0) | (cols >= grid['W']))),
                   'sampling_endpoints_checked': endpoint_pairs,
                   'sample_start_exact_node_rowcol_matches': start_matches,
                   'sample_end_exact_node_rowcol_matches': end_matches,
                   'sample_endpoint_max_pixel_error': endpoint_max_error,
                   'endpoint_error_by_location': {
                       name: {'count': sum(hist.values()), 'exact_matches': hist[0],
                              'within_one_pixel': hist[0] + hist[1], 'max_pixel_error': max(hist, default=None),
                              'max_axis_pixel_error_histogram': dict(sorted(hist.items()))}
                       for name, hist in endpoint_groups.items()},
                   'edge_max_endpoint_pixel_error_histogram': dict(sorted(endpoint_errors.items())),
                   'edge_ids_endpoint_error_gt1': large_error_edges,
                   'empty_sample_edge_ids': [i for i, e in enumerate(edges) if not len(e[6])],
                   'field2_vs_endpoint_euclidean_max_abs_error': float(length_error.max()),
                   'negative_field2_count': int(np.sum(attrs[:, 0] < 0)),
                   'negative_field3_count': int(np.sum(attrs[:, 1] < 0))},
        'bounds': {'node_xy_min': nodes.min(axis=0).tolist(), 'node_xy_max': nodes.max(axis=0).tolist(),
                   'sample_row_min_max': [int(rows.min()), int(rows.max())] if len(rows) else None,
                   'sample_col_min_max': [int(cols.min()), int(cols.max())] if len(cols) else None},
        'coordinate_evidence': {
            'crs': grid['crs'], 'crs_status': 'declared by companion grid.json; pickle has no CRS metadata; no independent geodetic validation',
            'xy_status': 'interpreted as projected x,y; check bounds and endpoint agreement below',
            'rowcol_status': 'edge field6=row, field7=column tested against floor((y1-y)/dy), floor((x-x0)/dx)',
            'resolution_xy': [dx, dy], 'index_origin': 'zero-based interpretation tested against grid bounds',
            'field2': 'numeric; comparison to endpoint Euclidean distance supplied, source unit/meaning not explicitly documented',
            'field3': 'numeric; semantics not documented, preserved without interpretation',
            'field4': 'road-class strings observed', 'field5': 'boolean; semantics not documented, preserved without interpretation'},
        'road_class_counts': dict(Counter(e[4] for e in edges)),
        'limitations': ['No flood, road closure, travel direction, connectivity or reachability inference.',
                        'Endpoint agreement supports row/column interpretation; it does not validate original OSM geometry or acquisition time.'],
        'export_schema': {'nodes_xy': '(N,2), node id equals row index', 'edges_uv': '(E,2), original endpoint order',
                          'edge_fields_2_3': '(E,2), original numeric attributes', 'edge_field5': '(E,), original boolean',
                          'sample_offsets': '(E+1,), edge i samples are [offset[i]:offset[i+1]]',
                          'sample_rows': '(S,), original edge field6', 'sample_cols': '(S,), original edge field7',
                          'edge_field4.json': 'E strings in original edge order'}
    }
    arrays = dict(nodes_xy=nodes, edges_uv=uv, edge_fields_2_3=attrs, edge_field5=flags,
                  sample_offsets=offsets, sample_rows=rows, sample_cols=cols)
    require(all(not a.dtype.hasobject for a in arrays.values()), 'object export prohibited')
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'roadgraph_numeric.npz', **arrays)
    (output / 'edge_field4.json').write_text(json.dumps([e[4] for e in edges], ensure_ascii=False) + '\n')
    summary['exports'] = {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                          for name in ('roadgraph_numeric.npz', 'edge_field4.json')}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, default=Path('results/hengzhou-upstream/roadgraph'))
    parser.add_argument('--grid', type=Path, help='Companion grid.json, defaults to input sibling')
    args = parser.parse_args()
    require(args.input.stat().st_size <= MAX_BYTES, 'input exceeds byte limit')
    data = args.input.read_bytes()
    report = {'source': str(args.input), 'sha256': hashlib.sha256(data).hexdigest(),
              'bytes': len(data), 'decoder': 'pickletools data-only interpreter; no pickle deserialization',
              **static_report(data)}
    try:
        value, names = decode(data)
        report.update(status='decoded', globals=names, structure=describe(value))
        grid_path = args.grid or args.input.with_name('grid.json')
        if grid_path.exists():
            grid_bytes = grid_path.read_bytes()
            report['grid'] = {'source': str(grid_path), 'sha256': hashlib.sha256(grid_bytes).hexdigest(),
                              'value': json.loads(grid_bytes)}
            report['graph'] = extract_graph(value, report['grid']['value'], args.output)
            report['status'] = 'extracted'
        else:
            report['extraction_status'] = 'not attempted: companion grid missing'
    except Rejected as exc:
        report.update(status='rejected', reason=str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'inspection.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report['status'] in ('decoded', 'extracted') else 2


if __name__ == '__main__':
    raise SystemExit(main())
