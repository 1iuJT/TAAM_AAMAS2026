#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TAAM entry for the released model and data classes (9c359d7).

Use paper defaults and repair classifier training and stage-wise evaluation.
Place beside run.sh. See README_CN.txt for usage and reproduction limits.
"""
import argparse
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import sys
import time
import uuid

ENTRY_PATH = Path(__file__).resolve()

PAPER = {
    'doi': '10.65109/WSBG8309',
    'pdf_sha256': 'f4c81f0b441dae9a3fc28899b1a51c8383371932267153017ba6c127f38212b7',
    'official_commit_reference': '9c359d7f899791491a36ef376ab088a00e834452',
    'hyperparameters': {'epochs': 200, 'lr': .005, 'weight_decay': .0005,
                        'hidden_dim': 256, 'task_emb_dim': 6, 'num_heads': 2},
    'source_choices_not_paper_specified': {
        'validation_test_ratios': [.2, .2], 'rank': 4,
        'AMP': {'hops': [0, 2], 'alpha': .1, 'iterations': 10},
        'class_order': 'ascending labels; full pairs; remainder explicitly reported',
        'model_seeds': [0, 1, 2, 3, 4],
        'split_rng': 'released train_valid_test_split uses random_state=42',
        'AF_definition': 'mean old-task max-observed accuracy minus final accuracy',
    },
}


def boolean(value):
    if isinstance(value, bool):
        return value
    if value.lower() in {'true', '1', 'yes', 'y'}:
        return True
    if value.lower() in {'false', '0', 'no', 'n'}:
        return False
    raise argparse.ArgumentTypeError('Expected True or False')


def dictionary(value):
    """JSON, Python-literal dict, or original key:value;key:value syntax."""
    for parse in [json.loads, ast.literal_eval]:
        try:
            result = parse(value)
            if isinstance(result, dict):
                return result
        except (ValueError, SyntaxError, TypeError):
            pass
    result = {}
    try:
        for item in value.split(';'):
            key, val = item.split(':', 1)
            result[key.strip().strip("'\"")] = ast.literal_eval(val.strip())
    except (ValueError, SyntaxError):
        raise argparse.ArgumentTypeError('Use a JSON dict or key:value;key:value')
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default='CoraFull-CL')
    p.add_argument('--method', choices=['TAAM'], default='TAAM')
    p.add_argument('--backbone', choices=['SGC'], default='SGC')
    p.add_argument('--ILmode', choices=['classIL'], default='classIL')
    p.add_argument('--inter-task-edges', type=boolean, default=False)
    p.add_argument('--minibatch', type=boolean, default=False)
    p.add_argument('--gpu', type=int, default=0, help='Logical CUDA index, as in the original run.sh')
    p.add_argument('--device', default=None, help='cpu or cuda:N; overrides --gpu')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--seeds', type=int, nargs='+', default=None)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--lr', type=float, default=.005)
    p.add_argument('--weight-decay', type=float, default=.0005)
    p.add_argument('--n_cls_per_task', type=int, default=2)
    p.add_argument('--ratio_valid_test', type=float, nargs=2, default=[.2, .2])
    p.add_argument('--TAAM_args', type=dictionary, default=None)
    p.add_argument('--SGC_args', type=dictionary, default=None)
    p.add_argument('--loss-reduction', choices=['sum', 'mean'], default='sum',
                   help='sum follows Eq.11 literally; mean is a separately recorded source-style control')
    p.add_argument('--cls-balance', type=boolean, default=True)
    p.add_argument('--perform_testing', type=boolean, default=True)
    p.add_argument('--remainder-policy', choices=['released_drop', 'error'], default='released_drop')
    p.add_argument('--repo-root', type=Path, default=ENTRY_PATH.parent)
    p.add_argument('--ori_data_path', type=Path, default=Path('store/data'))
    p.add_argument('--data_path', type=Path, default=None)
    p.add_argument('--result_path', type=Path, default=None)
    p.add_argument('--cpu-threads', type=int, default=2)
    p.add_argument('--check-only', action='store_true', help='Check arguments and source files without ML imports or training')
    p.add_argument('--synthetic-smoke', action='store_true', help='Use tiny disjoint synthetic graphs; never paper results')
    a = p.parse_args(argv)
    if a.inter_task_edges or a.minibatch:
        p.error('This entry implements the paper no-inter-task-edge, full-batch protocol only.')
    if a.epochs < 1 or a.lr <= 0 or a.weight_decay < 0 or a.n_cls_per_task < 2 or a.cpu_threads < 1:
        p.error('Invalid training parameters; a task needs at least two new classes.')
    if min(a.ratio_valid_test) <= 0 or sum(a.ratio_valid_test) >= 1:
        p.error('Validation and test ratios must be positive and sum to less than one.')
    taam = {'h_dims': [256], 'task_emb_dim': 6, 'num_heads': 2, 'rank': 4}
    supplied = a.TAAM_args or {}
    if set(supplied) - set(taam):
        p.error('Unknown TAAM_args: ' + str(sorted(set(supplied) - set(taam))))
    taam.update(supplied)
    if taam['h_dims'] != [256] or any(type(taam[k]) is not int or taam[k] < 1
                                     for k in ['task_emb_dim', 'num_heads', 'rank']):
        p.error('TAAM h_dims must be [256]; architecture sizes must be positive integers.')
    a.TAAM_args = taam
    sgc = {'h_dims': [256], 'dropout': 0., 'bias': False, 'k': 2,
           'alpha': .05, 'batch_norm': False, 'linear_bias': False, 'linear': 'nn.Linear'}
    supplied = a.SGC_args or {}
    if set(supplied) - set(sgc):
        p.error('Unknown SGC_args: ' + str(sorted(set(supplied) - set(sgc))))
    sgc.update(supplied)
    if sgc != {'h_dims': [256], 'dropout': 0., 'bias': False, 'k': 2,
               'alpha': .05, 'batch_norm': False, 'linear_bias': False, 'linear': 'nn.Linear'}:
        p.error('This paper entry requires the stated frozen two-hop/two-linear-layer SGC256 configuration.')
    a.SGC_args = sgc
    a.seeds = a.seeds if a.seeds is not None else list(range(a.seed, a.seed + a.repeats))
    if not a.seeds or len(set(a.seeds)) != len(a.seeds):
        p.error('Use at least one distinct seed; duplicate seeds do not add repetitions.')
    a.repeats = len(a.seeds)
    return a


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(str(tmp), str(path))


def source_manifest(root):
    names = ['Backbones/gnns.py', 'Backbones/utils.py', 'Baselines/TAAM_model.py', 'Baselines/grace.py']
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError('Place train.py at the TAAM repository root or set --repo-root. Missing: ' + ', '.join(missing))
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def contract(args, sources):
    schedule = (args.epochs == 200 and args.lr == .005 and args.weight_decay == .0005
                and args.TAAM_args['task_emb_dim'] == 6 and args.TAAM_args['num_heads'] == 2
                and args.loss_reduction == 'sum' and not args.synthetic_smoke)
    return {'entry': 'reconstructed_paper_repaired_TAAM', 'paper': PAPER,
            'paper_defaults_used': schedule, 'paper_scores_reproduced': False,
            'repo_root': str(args.repo_root), 'sources_sha256': sources,
            'seeds': args.seeds, 'dataset': args.dataset, 'epochs': args.epochs,
            'lr': args.lr, 'weight_decay': args.weight_decay, 'TAAM_args': args.TAAM_args,
            'SGC_args': args.SGC_args, 'ratio_valid_test': args.ratio_valid_test,
            'n_cls_per_task': args.n_cls_per_task, 'loss_reduction': args.loss_reduction,
            'synthetic_split': [.5, .25, .25] if args.synthetic_smoke else None,
            'remainder_policy': args.remainder_policy,
            'permissions': {'split_graphs': 'pairwise_disjoint_train_validation_test',
                'training': 'current_train_graph_only', 'historical_raw_graph_optimization': False,
                'test': 'released_graph-level_AMP_route_then_all_seen_class_logits',
                'true_task_class_mask': False, 'test_driven_selection': False},
            'validation': 'reported_at_fixed_final_epoch; no checkpoint or hyperparameter selection',
            'repairs': ['new_classifier_in_optimizer', 'only_new_NSM_and_new_head_trainable',
                        'new_class_only_CE_Eq11', 'stage_aligned_test_model',
                        'old_head_blocks_bitwise_frozen'],
            'status': 'synthetic_smoke_only' if args.synthetic_smoke else 'paper_repaired_setting_not_score_reproduction'}


def load_runtime(root):
    # Disable optional OGB network version checks in this process.
    sys.modules.setdefault('outdated', None)
    sys.path.insert(0, str(root))
    import numpy as np
    import torch
    import dgl
    module = importlib.import_module('Baselines.TAAM_model')
    factory = importlib.import_module('Backbones.model_factory')
    utils = importlib.import_module('Backbones.utils')
    # Avoid accidentally importing a same-named module from another checkout.
    for imported in [module, factory, utils]:
        if root not in Path(imported.__file__).resolve().parents:
            raise RuntimeError('Imported a different TAAM checkout: ' + imported.__file__)
    return argparse.Namespace(np=np, torch=torch, dgl=dgl, module=module,
                              factory=factory, utils=utils)


def make_model(args, dataset, runtime, device):
    """Use original TAAM.forward; concatenated original LogReg blocks form one head."""
    torch, upstream = runtime.torch, runtime.module

    class FrozenBlockClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList()

        def forward(self, features):
            return torch.cat([block(features) for block in self.blocks], dim=1)

    args.d_data, args.n_cls = dataset.d_data, dataset.n_cls
    backbone = runtime.factory.get_model(dataset, args).to(device)
    backbone.requires_grad_(False)
    model = upstream.TAAM(backbone, args).to(device)
    model.classifier = FrozenBlockClassifier().to(device)
    model.requires_grad_(False)  # Includes LayerNorm's identity-initialized affine parameters.
    return model


def append_task(model, args, runtime, graph, features, classes, device):
    torch, upstream = runtime.torch, runtime.module
    model.requires_grad_(False)
    nsm = upstream.AttentionalFiLMGenerator(args.TAAM_args['task_emb_dim'], args.d_data,
        args.d_data, num_heads=args.TAAM_args['num_heads'], rank=args.TAAM_args['rank']).to(device)
    head = upstream.LogReg(256, len(classes)).to(device)
    model.film_generators.append(nsm)
    model.classifier.blocks.append(head)
    rows = torch.arange(graph.num_nodes(), device=device)
    model.task_prototypes.append(model._get_prototype(graph, features, rows).detach().cpu())
    model.tasks += 1
    params = list(nsm.parameters()) + list(head.parameters())
    assert {id(p) for p in model.parameters() if p.requires_grad} == {id(p) for p in params}
    return params


def train_task(model, args, runtime, graph, classes, seen, task, device):
    torch = runtime.torch
    graph = graph.to(device)
    features = graph.ndata['feat']
    labels = graph.ndata['label'].reshape(-1).long()
    lookup = torch.full((max(classes) + 1,), -1, dtype=torch.long, device=device)
    lookup[torch.tensor(classes, device=device)] = torch.arange(len(classes), device=device)
    if labels.numel() == 0 or int(labels.min()) < 0 or int(labels.max()) >= len(lookup):
        raise ValueError('Invalid/empty current training graph labels')
    local = lookup[labels]
    if bool((local < 0).any()):
        raise ValueError('A training graph contains classes outside the arriving task')
    counts = torch.bincount(local, minlength=len(classes))
    if bool((counts == 0).any()):
        raise ValueError('An arriving class has no training nodes')
    params = append_task(model, args, runtime, graph, features, classes, device)
    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    before = {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad}
    weights = counts.float().reciprocal()
    start = time.perf_counter()
    gradient_norms = {}
    for epoch in range(args.epochs):
        model.train()
        model.sgc_backbone.eval()
        optimizer.zero_grad()
        logits = model(graph, features, task)
        loss = torch.nn.functional.cross_entropy(logits[:, len(seen):], local,
                                                weight=weights, reduction=args.loss_reduction)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Non-finite training loss')
        loss.backward()
        if epoch == 0:
            gradient_norms = {key: float(sum(p.grad.detach().square().sum() for p in values if p.grad is not None).sqrt())
                for key, values in [('new_nsm', model.film_generators[-1].parameters()),
                                    ('new_classifier', model.classifier.blocks[-1].parameters())]}
        optimizer.step()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    model.requires_grad_(False)
    model.eval()
    after = dict(model.named_parameters())
    if not all(torch.equal(value, after[name]) for name, value in before.items()):
        raise AssertionError('Frozen backbone, old NSM or old classifier parameters changed')
    return {'loss': float(loss.detach()), 'fit_seconds': time.perf_counter() - start,
            'frozen_parameters_unchanged': True, 'first_step_gradient_norms': gradient_norms,
            'nsm_count': len(model.film_generators), 'prototype_count': len(model.task_prototypes),
            'classifier_blocks': len(model.classifier.blocks),
            'optimizer_parameter_count': sum(p.numel() for p in params),
            'new_classes': classes, 'training_nodes': graph.num_nodes()}


def evaluate(model, runtime, graph, classes, seen, device, balanced=True):
    """No ground-truth cohort/task index enters the model or class candidate set."""
    torch = runtime.torch
    graph = graph.to(device)
    features = graph.ndata['feat']
    model.eval()
    with torch.no_grad():
        rows = torch.arange(graph.num_nodes(), device=device)
        if not len(rows):
            raise ValueError('Empty validation/test graph')
        route = model.infer_task_id(graph, features, rows)
        scores = model(graph, features, route)
        if scores.shape[1] != len(seen):
            raise AssertionError('Inference must retain every seen class')
        prediction = torch.tensor(seen, device=device)[scores.argmax(1)]
    # Truth is read only after prediction for metric computation.
    truth = graph.ndata['label'].reshape(-1).long()
    correct = prediction == truth
    per_class = {}
    for label in classes:
        mask = truth == label
        if not bool(mask.any()):
            raise ValueError('Class %s has no held-out nodes' % label)
        per_class[str(label)] = float(correct[mask].float().mean())
    accuracy = sum(per_class.values()) / len(per_class) if balanced else float(correct.float().mean())
    return {'accuracy': accuracy, 'node_micro': float(correct.float().mean()),
            'per_class': per_class, 'route': route, 'nodes': len(rows),
            'seen_classes': list(seen)}, prediction.cpu(), truth.cpu()


def task_sequence(dataset, args):
    available = sorted(int(c) for c in dataset.tr_va_te_split)
    extra = len(available) % args.n_cls_per_task
    if extra and args.remainder_policy == 'error':
        raise ValueError('Incomplete final task; select --remainder-policy released_drop explicitly')
    omitted = available[-extra:] if extra else []
    retained = available[:-extra] if extra else available
    if not retained:
        raise ValueError('No complete tasks')
    return [retained[i:i + args.n_cls_per_task] for i in range(0, len(retained), args.n_cls_per_task)], omitted


def graphs_for_task(dataset, classes, runtime):
    """Use original independent-graph loader, reject old combined-graph returns."""
    value = dataset.get_graph(tasks_to_retain=classes)
    if len(value) != 5:
        raise RuntimeError('Expected released strict-inductive get_graph returning 5 items; old combined-graph versions are unsupported')
    graphs = list(value[:3])
    ids = [set(int(n) for c in classes for n in dataset.tr_va_te_split[c][split]) for split in range(3)]
    if any(ids[i] & ids[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError('Raw train/validation/test node sets overlap')
    for index, graph in enumerate(graphs):
        if graph.num_nodes() != len(ids[index]):
            raise ValueError('Graph/node split size mismatch')
        if set(graph.ndata['label'].reshape(-1).tolist()) != set(classes):
            raise ValueError('Held-out graph lacks a task class or contains an unknown class')
        nid = getattr(runtime.dgl, 'NID', None)
        if nid is not None and nid in graph.ndata:
            if graph.ndata[nid].tolist() != sorted(ids[index]):
                raise ValueError('Raw node IDs differ from the archived prediction order')
    return graphs, {'classes': classes, 'train': sorted(ids[0]), 'validation': sorted(ids[1]), 'test': sorted(ids[2])}


def synthetic_dataset(runtime, args):
    """Three two-class tasks with strictly separate graphs; no real-data claims."""
    torch, dgl = runtime.torch, runtime.dgl
    width, nclasses, perclass = 8, args.n_cls_per_task * 3, 12
    labels = torch.arange(nclasses).repeat_interleave(perclass)
    features = torch.randn(len(labels), width) + torch.nn.functional.one_hot(labels % width, width).float() * 3
    src, dst = [], []
    for c in range(nclasses):
        nodes = list(range(c * perclass, (c + 1) * perclass))
        src.extend(nodes)
        dst.extend(nodes[1:] + nodes[:1])
    g = dgl.graph((src + dst, dst + src), num_nodes=len(labels))
    g.ndata['feat'], g.ndata['label'] = features, labels
    splits = {c: [list(range(c * perclass + a, c * perclass + b)) for a, b in [(0, 6), (6, 9), (9, 12)]] for c in range(nclasses)}
    return runtime.utils.incremental_graph_trans_([[g, labels], splits], nclasses)


def matrix_metrics(matrix):
    if not matrix:
        raise ValueError('No stages')
    final = matrix[-1]
    old = range(len(final) - 1)
    forgetting = [max(matrix[t][j] for t in range(j, len(matrix))) - final[j] for j in old]
    bwt = [final[j] - matrix[j][j] for j in old]
    return {'AA': sum(final) / len(final),
            'MA': sum(sum(row) / len(row) for row in matrix) / len(matrix),
            'AF': sum(forgetting) / len(forgetting) if forgetting else 0.,
            'BWT': sum(bwt) / len(bwt) if bwt else 0.,
            'units': 'fraction; multiply by 100 for percent / percentage points'}


def run_seed(args, runtime, output, seed):
    torch, np, dgl = runtime.torch, runtime.np, runtime.dgl
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dgl.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device or ('cuda:%d' % args.gpu))
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; use --device cpu for small checks')
        torch.cuda.set_device(device)
    args.seed = seed
    directory = output / ('seed_%d' % seed)
    directory.mkdir()
    args.data_path.mkdir(parents=True, exist_ok=True)
    dataset = (synthetic_dataset(runtime, args) if args.synthetic_smoke else
               runtime.utils.NodeLevelDataset(args.dataset, ratio_valid_test=args.ratio_valid_test,
                                              args=args, default_split=False))
    tasks, omitted = task_sequence(dataset, args)
    args.n_tasks, args.task_seq = len(tasks), tasks
    model = make_model(args, dataset, runtime, device)
    seen, records, val_matrix, test_matrix, manifest = [], [], [], [], []
    for task, classes in enumerate(tasks):
        graphs, split = graphs_for_task(dataset, classes, runtime)
        manifest.append(split)
        audit = train_task(model, args, runtime, graphs[0], classes, seen, task, device)
        seen.extend(classes)
        validation, testing = [], []
        for cohort in range(task + 1):
            # Raw historical graphs are evaluator inputs only, never fit inputs.
            historical, _ = graphs_for_task(dataset, tasks[cohort], runtime)
            for split_name, index, rows in [('validation', 1, validation), ('test', 2, testing)]:
                if split_name == 'test' and not args.perform_testing:
                    continue
                result, pred, truth = evaluate(model, runtime, historical[index], tasks[cohort], seen, device, args.cls_balance)
                rows.append(result)
                prediction_dir = directory / 'predictions' / split_name
                prediction_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(str(prediction_dir / ('stage_%02d_cohort_%02d.npz' % (task, cohort))),
                    truth=truth.numpy(), prediction=pred.numpy(), route=np.asarray(result['route']),
                    seen_classes=np.asarray(seen), stage=np.asarray(task),
                    raw_node_ids=np.asarray(manifest[cohort][split_name]))
        val_matrix.append([r['accuracy'] for r in validation])
        if args.perform_testing:
            test_matrix.append([r['accuracy'] for r in testing])
        record = {'stage': task, 'seen_classes': list(seen), 'audit': audit,
                  'validation': validation, 'test': testing}
        records.append(record)
        checkpoint = {'stage': task, 'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
            'task_prototypes': [v.cpu() for v in model.task_prototypes], 'seen_classes': list(seen),
            'task_sequence': tasks[:task + 1], 'architecture': args.TAAM_args,
            'rng': {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()},
            'restore_contract': 'construct original TAAM plus one original NSM and LogReg block per task before load_state_dict',
            'resume_supported_by_this_cli': False}
        torch.save(checkpoint, str(directory / ('stage_%02d.pt' % task)))
        write_json(directory / 'manifest.json', {'tasks': manifest, 'omitted_remainder_labels': omitted,
                   'data_split_seed_source': 'source_random_state_42' if not args.synthetic_smoke else 'synthetic_fixed_splits'})
        write_json(directory / 'stages.json', records)
        print(json.dumps({'seed': seed, 'stage': task, 'NSMs': len(model.film_generators),
                          'classes': len(seen), 'validation_AA': sum(val_matrix[-1]) / len(val_matrix[-1]),
                          'test_AA': sum(test_matrix[-1]) / len(test_matrix[-1]) if test_matrix else None}), flush=True)
    result = {'seed': seed, 'dataset': args.dataset, 'status': 'synthetic_smoke_only' if args.synthetic_smoke else 'completed',
              'tasks': len(tasks), 'retained_classes': len(seen), 'omitted_remainder_labels': omitted,
              'validation': matrix_metrics(val_matrix),
              'test': matrix_metrics(test_matrix) if test_matrix else None,
              'class_balanced_within_task': args.cls_balance,
              'matrix_definition': 'A[training_stage][evaluation_cohort]; graph-wise routing, all-seen class columns',
              'paper_performance_reproduced': False}
    write_json(directory / 'summary.json', result)
    return result


def main(argv=None):
    args = parse_args(argv)
    args.repo_root = args.repo_root.expanduser().resolve()
    sources = source_manifest(args.repo_root)
    settings = contract(args, sources)
    if args.check_only:
        print(json.dumps(settings, ensure_ascii=False, indent=2))
        return 0
    os.chdir(str(args.repo_root))  # Several released raw loaders use relative paths.
    output = args.result_path or Path('results') / ('taam_paper_' + time.strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:6])
    output = output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Output directory is nonempty; use a fresh --result_path: ' + str(output))
    output.mkdir(parents=True, exist_ok=True)
    args.data_path = (args.data_path or output / 'splits').expanduser().resolve()
    args.ori_data_path = args.ori_data_path.expanduser().resolve()
    settings['entry_sha256'] = hashlib.sha256(ENTRY_PATH.read_bytes()).hexdigest()
    write_json(output / 'config.json', settings)
    try:
        print('Loading released TAAM modules...', flush=True)
        runtime = load_runtime(args.repo_root)
        settings['runtime'] = {'python': sys.version, 'torch': runtime.torch.__version__,
                               'dgl': runtime.dgl.__version__}
        write_json(output / 'config.json', settings)
        results = [run_seed(args, runtime, output, seed) for seed in list(args.seeds)]
        metric_set = 'test' if args.perform_testing else 'validation'
        aggregate = {}
        for name in ['AA', 'MA', 'AF', 'BWT']:
            values = [r[metric_set][name] for r in results]
            aggregate[name] = {'mean': float(runtime.np.mean(values)),
                               'sample_sd': float(runtime.np.std(values, ddof=1)) if len(values) > 1 else None}
        write_json(output / 'summary.json', {'runs': results, 'n': len(results), 'aggregate': aggregate,
                    'metric_set': metric_set, 'selection': 'fixed_paper_configuration; no_test_based_selection'})
        print('COMPLETED', str(output), flush=True)
    except Exception as exc:
        write_json(output / 'failure.json', {'status': 'failed', 'error': str(exc),
                    'type': type(exc).__name__, 'formal_results_eligible': False})
        raise
    return 0


if __name__ == '__main__':
    sys.exit(main())
