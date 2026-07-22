#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from diffusers import FluxPipeline

def main():
 p=argparse.ArgumentParser(); p.add_argument('--model',default='black-forest-labs/FLUX.1-dev'); p.add_argument('--lora',required=True); p.add_argument('--trigger',required=True); p.add_argument('--product-class',default='titanium eyeglasses'); p.add_argument('--output',required=True); p.add_argument('--scale',type=float,default=.9); p.add_argument('--seed',type=int,default=6060); a=p.parse_args()
 out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
 pipe=FluxPipeline.from_pretrained(a.model,torch_dtype=torch.bfloat16)
 pipe.load_lora_weights(a.lora); pipe.enable_model_cpu_offload()
 base=f'{a.trigger} {a.product_class}'
 prompts={
 'front':f'studio product photograph of {base}, exact front view, clean white background, symmetrical frame',
 'three_quarter':f'studio product photograph of {base}, 45 degree three quarter view, accurate bridge and thin temples',
 'side':f'strict side profile product photograph of {base}, accurate hinge, temple length and ear tip, white background',
 'wearing':f'Asian adult wearing {base}, neutral expression, three quarter portrait, clean studio lighting',
 'macro':f'macro product photograph of the hinge and nose pad of {base}, realistic titanium texture',
 'stress':f'{base} worn by a different model outdoors in natural light, accurate product identity and proportions'
 }
 gen=torch.Generator('cpu').manual_seed(a.seed)
 manifest=[]
 for name,prompt in prompts.items():
  img=pipe(prompt,num_inference_steps=28,guidance_scale=3.5,height=1024,width=1024,generator=gen,joint_attention_kwargs={'scale':a.scale}).images[0]
  fn=f'{name}.png'; img.save(out/fn); manifest.append({'file':fn,'prompt':prompt})
 (out/'prompts.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__': main()
