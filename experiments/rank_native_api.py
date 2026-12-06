"""Small ctypes binding for the x86-64 Windows CPU release of llama.cpp b13032."""
import ctypes as C
import os

import numpy as np


Int, UInt, Ptr, Bool = C.c_int32, C.c_uint32, C.c_void_p, C.c_bool


def fields(names, kind):
    return [(name, kind) for name in names.split()]


class ModelParams(C.Structure):
    _fields_ = (fields('devices tensor_buft_overrides', Ptr)
                + fields('n_gpu_layers split_mode load_mode lazy_mode main_gpu', Int)
                + fields('tensor_split progress_callback progress_callback_user_data kv_overrides', Ptr)
                + fields('vocab_only check_tensors use_extra_bufts no_host no_alloc load_mtp', Bool))


class ContextParams(C.Structure):
    _fields_ = (fields('n_ctx n_batch n_ubatch n_seq_max n_rs_seq n_outputs_max n_outputs_max_per_seq', UInt)
                + fields('n_threads n_threads_batch ctx_type rope_scaling_type pooling_type attention_type flash_attn_type', Int)
                + fields('rope_freq_base rope_freq_scale yarn_ext_factor yarn_attn_factor yarn_beta_fast yarn_beta_slow', C.c_float)
                + [('yarn_orig_ctx', UInt)] + fields('cb_eval cb_eval_user_data', Ptr)
                + fields('type_k type_v', Int) + [('moe_cache_size', C.c_size_t), ('moe_cache_cpu_share', C.c_float)]
                + fields('abort_callback abort_callback_data', Ptr)
                + fields('embeddings offload_kqv no_perf op_offload swa_full kv_unified', Bool)
                + [('samplers', Ptr), ('n_samplers', C.c_size_t), ('ctx_other', Ptr)])


class Batch(C.Structure):
    _fields_ = [('n_tokens', Int)] + fields('token embd pos n_seq_id seq_id logits', Ptr)


class Runtime:
    def __init__(self, directory):
        directory = directory.resolve()
        self.dll_directory = os.add_dll_directory(str(directory))
        self.ggml = C.CDLL(str(directory/'ggml.dll'))
        load = self.ggml.ggml_backend_load_all_from_path
        load.argtypes, load.restype = [C.c_char_p], None
        load(os.fsencode(directory))
        self.dll = C.CDLL(str(directory/'llama.dll'))
        float_ptr = C.POINTER(C.c_float)
        signatures = {
            'backend_init': (None,), 'model_default_params': (ModelParams,),
            'context_default_params': (ContextParams,), 'model_load_from_file': (Ptr, C.c_char_p, ModelParams),
            'model_get_vocab': (Ptr, Ptr), 'vocab_n_tokens': (Int, Ptr), 'model_n_embd': (Int, Ptr),
            'tokenize': (Int, Ptr, C.c_char_p, Int, Ptr, Int, Bool, Bool),
            'init_from_model': (Ptr, Ptr, ContextParams), 'get_memory': (Ptr, Ptr), 'memory_clear': (None, Ptr, Bool),
            'decode': (Int, Ptr, Batch), 'get_logits_ith': (float_ptr, Ptr, Int),
            'get_embeddings_ith': (float_ptr, Ptr, Int), 'free': (None, Ptr), 'model_free': (None, Ptr),
            'set_embeddings': (None,Ptr,Bool),
        }
        for name, (result, *args) in signatures.items():
            fn = getattr(self.dll, 'llama_' + name)
            fn.argtypes, fn.restype = args, result
            setattr(self, name, fn)
        self.backend_init()


class Model:
    def __init__(self, runtime, path, threads=4, embeddings=True, *, context_size=64, gpu_layers=0, device=None, flash_attn=None):
        self.api = runtime
        model = runtime.model_default_params()
        model.n_gpu_layers = gpu_layers
        if device is not None:
            self.devices=(Ptr*2)(device,None)
            model.devices=C.cast(self.devices,Ptr)
        self.model = runtime.model_load_from_file(os.fsencode(path.resolve()), model)
        if not self.model:
            raise RuntimeError(f'Cannot open {path}')
        self.vocab = runtime.model_get_vocab(self.model)
        self.v = runtime.vocab_n_tokens(self.vocab)
        self.d = runtime.model_n_embd(self.model)
        context = runtime.context_default_params()
        if flash_attn is not None:
            context.flash_attn_type = int(flash_attn)
        context.n_ctx = context.n_batch = context.n_ubatch = context_size
        context.pooling_type = context.attention_type = 0  # none, causal
        self.embeddings = embeddings
        context.embeddings = embeddings  # expose raw post-final-norm hidden as well as output logits
        context.n_threads = context.n_threads_batch = threads
        self.context = runtime.init_from_model(self.model, context)
        if not self.context:
            runtime.model_free(self.model)
            raise RuntimeError('Cannot create context')

    def tokens(self, text):
        data = text.encode('utf8')
        ids = np.empty(len(data) + 16, dtype=np.int32)
        n = self.api.tokenize(self.vocab, data, len(data), ids.ctypes.data, ids.size, False, False)
        if n < 0:
            raise RuntimeError(f'Tokenization failed: {n}')
        return ids[:n].tolist()

    def decode(self, ids, positions):
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        mask = np.zeros(len(ids), dtype=np.int8)
        mask[np.asarray(positions) - 1] = 1
        batch = Batch(len(ids), ids.ctypes.data, None, None, None, None, mask.ctypes.data)
        self.api.memory_clear(self.api.get_memory(self.context), True)
        rc = self.api.decode(self.context, batch)
        if rc:
            raise RuntimeError(f'llama_decode returned {rc}')
        def rows(accessor, width):
            result = []
            for pos in positions:
                pointer = accessor(self.context, pos-1)
                if not pointer:
                    raise RuntimeError(f'No native output for token {pos}')
                result.append(np.ctypeslib.as_array(pointer, shape=(width,)).copy())
            return np.stack(result)
        scores = rows(self.api.get_logits_ith, self.v)
        hidden = rows(self.api.get_embeddings_ith, self.d) if self.embeddings else None
        return scores, hidden

    def close(self):
        self.api.free(self.context)
        self.api.model_free(self.model)
