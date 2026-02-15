"""
Train Ultralytics YOLO-pose model on HR-LSPET dataset
"""
from ultralytics import YOLO
import torch

# Test on a sample image
# results = model.predict('yolo_dataset/images/val/im00001.png', save=True)

if __name__ == "__main__":
    # Load a pretrained YOLO-pose model
    # Available models: yolov8n-pose.pt, yolov8s-pose.pt, yolov8m-pose.pt, yolov8l-pose.pt, yolov8x-pose.pt
    # Available models: yolo11n-pose.pt, yolo11s-pose.pt, yolo11m-pose.pt, yolo11l-pose.pt, yolo11x-pose.pt
    model = YOLO('yolo11n-pose')  # nano model (fastest)

    # Train the model
    results = model.train(
        data='yolo_dataset/cfg.yaml',  # path to dataset YAML
        epochs=100,  # number of training epochs
        imgsz=640,  # input image size
        batch=64,  # batch size
        name='hr_lspet_pose',  # experiment name

        # Optional parameters
        device=0,  # GPU device, e.g. 0 or 0,1,2,3 or 'cpu'
        workers=8,  # number of dataloader workers
        patience=50,  # early stopping patience
        save=True,  # save checkpoints
        save_period=10,  # save checkpoint every N epochs

        # Augmentation
        degrees=10.0,  # rotation augmentation
        translate=0.1,  # translation augmentation
        scale=0.5,  # scale augmentation
        flipud=0.0,  # vertical flip probability
        fliplr=0.5,  # horizontal flip probability

        # Learning rate
        lr0=0.01,  # initial learning rate
        lrf=0.01,  # final learning rate factor

        # Advanced
        pretrained=True,  # use pretrained weights
        optimizer='AdamW',  # optimizer: SGD, Adam, AdamW
        resume=False,  # resume training from last checkpoint
    )

    # Evaluate the model on validation set
    metrics = model.val()

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Results saved to: {model.trainer.save_dir}")
    print(f"Best weights: {model.trainer.best}")
    print(f"Last weights: {model.trainer.last}")