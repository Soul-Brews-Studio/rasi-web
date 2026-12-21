# onnx-info.py <model.onnx>...: inputs, outputs, and the metadata the exporter wrote into each file
import sys, onnx
for path in sys.argv[1:]:
    m = onnx.load(path, load_external_data=False)
    meta = {p.key: p.value for p in m.metadata_props}
    dims = lambda v: 'x'.join(str(d.dim_value) for d in v.type.tensor_type.shape.dim)
    etype = lambda v: onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type)
    print(path)
    print('  input ', m.graph.input[0].name, dims(m.graph.input[0]), etype(m.graph.input[0]))
    print('  output', m.graph.output[0].name, dims(m.graph.output[0]), etype(m.graph.output[0]))
    print('  opset ', m.opset_import[0].version, '| nodes', len(m.graph.node))
    for k in ('description', 'license', 'version', 'imgsz', 'names'):
        print(f'  {k:11s}', meta.get(k))
