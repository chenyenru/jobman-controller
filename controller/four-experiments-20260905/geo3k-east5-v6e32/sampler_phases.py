"""Pinned sampler preparation/finalization for staged grouped-decode experiments.

Only the original generate_with_tokens decode block is omitted. The caller must
run decode, retain each prepared group's RNG stream, and pass the corresponding
prompt tokens/EOS IDs to finalize. Preparation already samples the first token.
This module never patches the sampler or enables a training optimization.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib
from pathlib import Path
from typing import Any, NamedTuple
import weakref


SOURCE_SHA256 = '5aea22a0a35d36d63ffc9ec441497042c68289d423cdb3dcb1e6b2925ce061ba'


class Prepared(NamedTuple):
    state: Any
    prompt_tokens: Any
    eos_ids: Any


_FUNCTIONS = weakref.WeakKeyDictionary()


def _assigned_name(node):
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
        return target.id if isinstance(target, ast.Name) else None
    return None


def _only(nodes, description):
    if len(nodes) != 1:
        raise RuntimeError('Pinned sampler boundary mismatch: ' + description)
    return nodes[0]


def _build(module):
    path = Path(module.__file__).resolve()
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise RuntimeError('Sampler phase extraction refused: source SHA256 mismatch')
    tree = ast.parse(source, filename=str(path))
    sampler_class = _only([node for node in tree.body if isinstance(node, ast.ClassDef)
                          and node.name == 'Qwen3VLSampler'], 'sampler class')
    method = _only([node for node in sampler_class.body if isinstance(node, ast.FunctionDef)
                   and node.name == 'generate_with_tokens'], 'generate method')
    prefill_index = _only([index for index, node in enumerate(method.body)
                          if _assigned_name(node) == 'state'], 'prefill state assignment')
    prefill_call = method.body[prefill_index].value
    if not (isinstance(prefill_call, ast.Call)
            and isinstance(prefill_call.func, ast.Attribute)
            and isinstance(prefill_call.func.value, ast.Name)
            and prefill_call.func.value.id == 'self'
            and prefill_call.func.attr == '_prefill'):
        raise RuntimeError('Pinned sampler boundary mismatch: prefill call')
    finalize_index = _only([index for index, node in enumerate(method.body)
                           if _assigned_name(node) == 'token_buffer_np'], 'host output boundary')
    if _assigned_name(method.body[prefill_index + 1]) != 'stop_decode_heartbeat':
        raise RuntimeError('Pinned sampler boundary mismatch: decode heartbeat')
    omitted = ast.Module(body=method.body[prefill_index + 1:finalize_index], type_ignores=[])
    decode_calls = [node for node in ast.walk(omitted) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == '_compiled_decode_fn']
    _only(decode_calls, 'one omitted decode call')

    prepare_method = copy.deepcopy(method)
    prepare_method.name = '_prepare'
    prepare_method.decorator_list = []
    prepare_method.body = copy.deepcopy(method.body[:prefill_index + 1])
    prepare_method.body.extend(ast.parse(
        'return _PhasePrepared(state, batch.input_tokens, eos_ids)').body)

    # The original suffix needs only state, EOS IDs, prompt width and the input
    # token array from batch. Rebind that one array expression; preserve the
    # original structural-mask trimming, logprob slicing and tokenizer calls.
    suffix = copy.deepcopy(method.body[finalize_index:])

    class InputTokens(ast.NodeTransformer):
        replacements = 0

        def visit_Attribute(self, node):
            if (isinstance(node.value, ast.Name) and node.value.id == 'batch'
                    and node.attr == 'input_tokens'):
                self.replacements += 1
                return ast.copy_location(ast.Name(id='prompt_tokens', ctx=node.ctx), node)
            return self.generic_visit(node)

    replace = InputTokens()
    suffix = [replace.visit(node) for node in suffix]
    if replace.replacements != 1:
        raise RuntimeError('Pinned sampler boundary mismatch: one prompt-token expression')
    finalize_method = ast.parse('def _finalize(self, state, prompt_tokens, eos_ids):\n    pass').body[0]
    finalize_method.body = ast.parse(
        'seq_len = prompt_tokens.shape[1]\n'
        # Split-phase duration is not original end-to-end generation time.
        'generate_start = None\n').body + suffix
    for phase in (prepare_method, finalize_method):
        if any(isinstance(node, ast.Attribute) and node.attr == '_compiled_decode_fn'
               for node in ast.walk(phase)):
            raise RuntimeError('Sampler phase unexpectedly contains a decode call')
    extracted = ast.fix_missing_locations(ast.Module(
        body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),
              prepare_method, finalize_method], type_ignores=[]))
    namespace = dict(vars(module))
    namespace['_PhasePrepared'] = Prepared
    exec(compile(extracted, str(path) + ':phases', 'exec'), namespace)
    return namespace['_prepare'], namespace['_finalize']


def _functions():
    module = importlib.import_module('qwen3vl.sampler')
    functions = _FUNCTIONS.get(module)
    if functions is None:
        functions = _build(module)
        _FUNCTIONS[module] = functions
    return functions


def prepare(sampler, **generate_kwargs) -> Prepared:
    """Run exact pinned input validation/encoding/prefill, without decode.

    All generate_with_tokens keyword parameters and defaults are preserved.
    In particular a scalar seed stays scalar; no per-row seed substitution is
    performed. Returned state owns the RNG after original first-token sampling.
    """
    prepare_fn, _ = _functions()
    return prepare_fn(sampler, **generate_kwargs)


def finalize(sampler, state, prompt_tokens, eos_ids):
    """Materialize a decoded state using the original EOS/logprob/text logic.

    Decode/heartbeat ownership belongs to the caller. Array conversion here
    synchronizes the output buffers, as in the original sampler suffix.
    """
    _, finalize_fn = _functions()
    if (getattr(prompt_tokens, 'ndim', None) != 2
            or state.token_buffer.shape[0] != prompt_tokens.shape[0]
            or state.token_buffer.shape[1] < prompt_tokens.shape[1]
            or state.num_input_tokens != prompt_tokens.shape[1]
            or state.total_sampling_steps != state.token_buffer.shape[1]
            or state.token_valid_mask.shape != state.token_buffer.shape
            or (state.sampled_logprobs_buffer is not None
                and state.sampled_logprobs_buffer.shape != state.token_buffer.shape)):
        raise ValueError('Prepared prompts and decoded buffers have incompatible shapes')
    return finalize_fn(sampler, state, prompt_tokens, eos_ids)
