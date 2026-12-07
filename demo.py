"""Run the compact complete GAN on a target machine and export real predictions.

This script was not executed during source preparation. The synthetic demo is
separate from the Inria and Massachusetts benchmark experiments.
"""
import argparse
import base64
import io
import json
from pathlib import Path


def png_url(array):
    from PIL import Image
    stream = io.BytesIO()
    Image.fromarray(array).save(stream,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode('ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--precision',choices=['fp32','fp16','bf16'],default='fp32')
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--output',default='artifacts/demo')
    args = parser.parse_args()
    from PIL import Image
    import torch
    from msrcgan.synthetic import make_scene
    from msrcgan.engine import train,read_checkpoint,load_generator
    from msrcgan.inference import predict,save_prediction
    from gpu_runtime import require_device,Precision
    root = Path(args.output).resolve()
    root.mkdir(parents=True,exist_ok=True)
    for split,seeds in [('train',range(21,29)),('val',range(801,803)),('test',range(901,903))]:
        rows = []
        for seed in seeds:
            rgb,mask = make_scene(seed,64)
            ip,mp = root/f'{seed}.png',root/f'{seed}_mask.png'
            Image.fromarray(rgb).save(ip)
            Image.fromarray(mask).save(mp)
            rows.append({'image':ip.name,'mask':mp.name,'group':f'synthetic-{seed}'})
        (root/f'{split}.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    cfg = {'generator':{'base_channels':8,'recurrent_steps':2,'attention_groups':3,'attention_kernels':[3,5,7]},
           'discriminator':{'base_channels':8,'norm_groups':4},
           'data':{'train':'train.json','val':'val.json','test':'test.json','channels':[0,1,2],
                   'image_scale':255,'foreground_values':[255],'background_values':[0],'ignore_values':[],
                   'crop_size':64,'patches_per_scene':1,'horizontal_flip':True,'vertical_flip':False,'translation_pixels':2},
           'training':{'output':'checkpoints','epochs':args.epochs,'batch_size':2,'workers':0,'seed':42,
                       'precision':args.precision,'lr':1e-3,'momentum':.9,'weight_decay':0.,'schedule':'step',
                       'step_size':15,'gamma':.5,'l1_weight':100.,'feature_matching_weight':0.,'clip_grad':1.,'update_order':'epoch'},
           'validation':{'size':64,'mode':'resize','overlap':16,'threshold':.5}}
    (root/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    train(root/'config.json',args.device)
    device = require_device(args.device)
    saved = read_checkpoint(root/'checkpoints/best.pt')
    generator = load_generator(saved,device)
    rgb,mask = make_scene(901,64)
    image = torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255
    probability = predict(generator,image,Precision(device,args.precision),64,'resize',16)
    save_prediction(image,probability,root/'prediction')
    payload = {'image':png_url(rgb),'target':png_url(mask),'probability':probability[0].flatten().tolist(),
               'caption':f'Actual compact MSR-cGAN output after {args.epochs} procedural training epochs. Held-out seed 901; no benchmark imagery or score.'}
    template = Path(__file__).with_name('demo.html').read_text(encoding='utf-8')
    marker = '<script id="demo-payload" type="application/json">null</script>'
    if marker not in template:
        raise ValueError('Missing viewer payload marker')
    template = template.replace(marker,'<script id="demo-payload" type="application/json">'+json.dumps(payload)+'</script>')
    (root/'MSR-cGAN_Demo.html').write_text(template,encoding='utf-8')
    print(f'Open {root / "MSR-cGAN_Demo.html"}')


if __name__=='__main__':
    main()
