"""MSR-cGAN training, held-out evaluation and generator-only prediction."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    commands = parser.add_subparsers(dest='command',required=True)
    training = commands.add_parser('train')
    training.add_argument('--config',default='gpu_config.json')
    training.add_argument('--resume')
    training.add_argument('--epochs',type=int)
    training.add_argument('--batch-size',type=int)
    training.add_argument('--output')
    validation = commands.add_parser('evaluate')
    validation.add_argument('--checkpoint',required=True)
    validation.add_argument('--manifest',required=True)
    validation.add_argument('--output',default='artifacts/evaluation.json')
    inference = commands.add_parser('predict')
    inference.add_argument('--checkpoint',required=True)
    inference.add_argument('--image',required=True)
    inference.add_argument('--output',default='artifacts/prediction')
    for p in (training,validation,inference):
        p.add_argument('--device',default='cuda:0')
        p.add_argument('--precision',choices=['fp32','fp16','bf16'])
    for p in (validation,inference):
        p.add_argument('--size',type=int,default=256)
        p.add_argument('--mode',choices=['tile','resize'],default='tile')
        p.add_argument('--overlap',type=int,default=64)
        p.add_argument('--threshold',type=float,default=.5)
    args = parser.parse_args()
    from msrcgan.engine import train,read_checkpoint,load_generator,evaluate
    from gpu_runtime import require_device,Precision
    if args.command=='train':
        print(train(args.config,args.device,args.resume,args.precision,args.epochs,args.batch_size,args.output))
        return
    if not 0 < args.threshold < 1:
        parser.error('--threshold must be in (0,1)')
    saved = read_checkpoint(args.checkpoint)
    device = require_device(args.device)
    model = load_generator(saved,device)
    precision = Precision(device,args.precision or saved['config']['training'].get('precision','fp32'))
    data = saved['config']['data']
    options = {'size':args.size,'mode':args.mode,'overlap':args.overlap,'threshold':args.threshold}
    if args.command=='evaluate':
        from msrcgan.data import load_manifest,assert_disjoint
        if data.get('train') and Path(data['train']).is_file():
            assert_disjoint(load_manifest(data['train']),load_manifest(args.manifest))
        report = evaluate(model,args.manifest,data,precision,options)
        path = Path(args.output)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
    else:
        from msrcgan.data import read_image
        from msrcgan.inference import predict,save_prediction
        image = read_image(args.image,data.get('channels',[0,1,2]),data.get('image_scale',255))
        probability = predict(model,image,precision,args.size,args.mode,args.overlap)
        save_prediction(image,probability,args.output,args.threshold)
        metadata = {'checkpoint':str(Path(args.checkpoint).resolve()),'image':str(Path(args.image).resolve()),
                    'settings':options,'mask_encoding':'0=background,255=building','display':'First three selected bands'}
        (Path(args.output)/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        print(f'Prediction saved to {Path(args.output).resolve()}')


if __name__=='__main__':
    main()
