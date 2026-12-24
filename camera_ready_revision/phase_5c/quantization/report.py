import json
from pathlib import Path
R=Path(__file__).resolve().parents[1]
lines=['# Warm inference measurements','','All latency values are milliseconds per batch. Throughput is rows per second using mean batch latency. Four warmups then 100 repetitions per cell. Three PyTorch CPU threads. CUDA synchronization surrounds each timed step.','']
for mode in ['fp32_cpu','fp32_gpu','fp16_gpu','int8_cpu','onnx_cpu']:
    r=json.loads((R/'results'/(mode+'.json')).read_text())
    lines.extend([f'## {mode}', '',f"Serialized {r['bytes']/1e6:.2f} MB. Torch load {r['torch_load_s']:.3f} s. Process peak {r['peak_process_MiB']:.1f} MiB. GPU peak allocated {r['peak_allocated_MiB']} MiB." if r['peak_allocated_MiB'] else f"Serialized {r['bytes']/1e6:.2f} MB. Torch load {r['torch_load_s']:.3f} s. Process peak {r['peak_process_MiB']:.1f} MiB.",''])
    if mode=='onnx_cpu':lines+=['ONNX Runtime loads the encoder and all heads in %.3f s. Generation uses the original PyTorch decoder and requires the separate 46.67 MB checkpoint. The graph size excludes that checkpoint.'%r['onnx_load_s'],'']
    lines+=['| Batch | Operation | Mean | Median | P95 | P99 | Rows/s |','|---:|---|---:|---:|---:|---:|---:|']
    for n,ops in r['latency'].items():
        for op,x in ops.items():
            lines.append(f'| {n} | {op} | '+' | '.join(f'{v:.3f}' for v in x.values())+' |')
    lines+=['',f"[Raw measurements and deviations](../results/{mode}.json)",'']
(R/'quantization/README.md').write_text('\n'.join(lines),encoding='utf8')

