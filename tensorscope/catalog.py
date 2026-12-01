"""Operator provenance shared by capture and manifest validation (no ML runtime)."""
def finalize_relations(items,blocks=28,heads=16):
    def set_inputs(key,values):
        if key in items:items[key]['inputs']={k:v for k,v in values.items() if v in items}
    set_inputs('embedding.output',{'Token IDs':'input.ids','Weight':'embedding.weight'})
    set_inputs('lm_head.output',{'Input':'lm_head.input','Weight':'lm_head.weight'})
    for key,axes in {'embedding.weight':['Vocabulary token','Hidden channel'],'embedding.output':['Token','Hidden channel'],'lm_head.weight':['Vocabulary token','Hidden channel'],'lm_head.output':['Token','Vocabulary token'],'input.ids':['Batch','Token'],'input.attention_mask':['Batch','Token'],'position.ids':['Position'],'rope.cos':['Token','Head channel'],'rope.sin':['Token','Head channel']}.items():
        if key in items:items[key]['axes']=axes
    for b in range(blocks):
        base=f'b{b:02d}'
        for role in 'qkvo':set_inputs(base+f'.attn.{role}.output',{'Input':base+f'.attn.{role}.input','Weight':base+f'.attn.{role}.weight'})
        set_inputs(base+'.attention.residual',{'Residual input':base+'.input','Attention output':base+'.attn.o.output'})
        set_inputs(base+'.output',{'Residual input':base+'.attention.residual','FFN output':base+'.ffn.down'})
        set_inputs(base+'.ffn.silu',{'Input':base+'.ffn.gate'})
        set_inputs(base+'.attn.o.input',{f'Head {h} PV':f'{base}.h{h:02d}.pv' for h in range(heads)})
        for h in range(heads):
            hb=f'{base}.h{h:02d}'
            for role in 'qk':
                set_inputs(hb+f'.{role}.norm',{'Input':hb+f'.{role}.linear','Shared norm weight':base+f'.attn.{role}_norm.weight','All-head FP32 variance':base+f'.attn.{role}_norm.variance','All-head FP32 normalized':base+f'.attn.{role}_norm.normalized_fp32'})
                set_inputs(hb+f'.{role}.rope',{'Input':hb+f'.{role}.norm','Cos':'rope.cos','Sin':'rope.sin','Positions':'position.ids'})
    for item in items.values():
        for key,value in (item.get('inputs') or {}).items():
            if value not in items:raise ValueError(f"悬空算子引用：{item['id']} / {key} → {value}")
    return items
