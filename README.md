无人机图像语义分割数据集（aeroscapes数据集）3269张图像
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b0c609456010409e946d9e65bd194954.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d4eaa69dc5ff47f78981ba4698b17ba3.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8f7a85bcf3514b78aebb9281dfba35c2.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0fbe774de19e41eea626705b700e9784.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4fe9d6a56b5e47168af3043845fc133b.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b7546358628d44b2b7293a3887182c42.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ae4d0b5eef814a10a49a82110fe98448.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/70fd8f49140c4f3aa90e2f99134b9aa6.png)
假设同学你已经有了一个预训练的DeepLabv3+模型，并且在AeroScapes数据集上进行推理。

### 环境设置

1. **CUDA驱动**：确保你的系统已正确安装了适合你GPU型号的CUDA驱动。
2. **Anaconda安装**：下载并安装[Anaconda](https://www.anaconda.com/products/distribution)，它可以帮助我们管理Python虚拟环境。
3. **创建Python虚拟环境**：
    ```bash
    conda create --name deeplab_env python=3.8
    conda activate deeplab_env
    ```

4. **安装必要的依赖项**：
    - PyTorch: 根据你的CUDA版本选择合适的PyTorch安装命令，例如：
      ```bash
      pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu113
      ```
    - OpenCV: 用于图像处理。
      ```bash
      pip install opencv-python
      ```
    - 其他可能需要的库：
      ```bash
      pip install numpy matplotlib
      ```

### 数据准备

假设你的AeroScapes数据集结构如下所示：

```
aeroscapes/
├── images/
│   ├── train/
│   │   ├── img_00001.jpg
│   │   └── ...
│   ├── val/
│   │   ├── img_00001.jpg
│   │   └── ...
├── masks/
│   ├── train/
│   │   ├── img_00001.png
│   │   └── ...
│   ├── val/
│   │   ├── img_00001.png
│   │   └── ...
```

### 模型定义

首先定义DeepLabv3+模型。这里使用的是`torchvision`中的预定义模型。

```python
import torch
import torchvision.models as models
from torchvision.models.segmentation.deeplabv3 import DeepLabHead

def create_model(num_classes):
    model = models.segmentation.deeplabv3_resnet101(pretrained=True, progress=True)
    model.classifier = DeepLabHead(2048, num_classes)
    return model
```

### 加载预训练模型

假设你已经有一个训练好的模型权重文件`deeplabv3_plus.pth`。

```python
# 定义类别数量
num_classes = 12  # AeroScapes数据集有12个类别

# 创建模型
model = create_model(num_classes)

# 加载预训练权重
model.load_state_dict(torch.load('deeplabv3_plus.pth'))
model.eval()  # 设置为评估模式
```

### 推理代码

```python
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def preprocess_image(image_path, input_size=(512, 512)):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(input_size, Image.BILINEAR)
    image = np.array(image, dtype=np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))  # HWC -> CHW
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return torch.from_numpy(image)

def postprocess_output(output, original_size):
    output = output.squeeze().cpu().numpy()
    output = np.argmax(output, axis=0)  # 获取每个像素的最大概率类别
    output = cv2.resize(output.astype(np.uint8), original_size, interpolation=cv2.INTER_NEAREST)
    return output

def visualize_segmentation(image_path, mask):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(mask, cmap='jet', alpha=0.6)
    plt.title("Segmentation Mask")
    plt.axis("off")

    plt.show()

# 示例推理
image_path = 'path/to/your/image.jpg'
input_tensor = preprocess_image(image_path)

with torch.no_grad():
    output = model(input_tensor)['out']

original_size = Image.open(image_path).size[::-1]  # (height, width)
segmentation_mask = postprocess_output(output, original_size)

visualize_segmentation(image_path, segmentation_mask)
```

### 评估代码

如果你想要在验证集上评估模型性能，可以使用以下代码：

```python
from sklearn.metrics import jaccard_score
import os

def evaluate_model(model, data_loader, device):
    model.to(device)
    model.eval()
    
    iou_scores = []
    
    with torch.no_grad():
        for images, masks in data_loader:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)['out']
            predictions = torch.argmax(outputs, dim=1).cpu().numpy()
            masks = masks.cpu().numpy()
            
            for pred, mask in zip(predictions, masks):
                iou = jaccard_score(mask.flatten(), pred.flatten(), average='macro')
                iou_scores.append(iou)
    
    return np.mean(iou_scores)

# 假设你有一个DataLoader
# val_loader = ...
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# mean_iou = evaluate_model(model, val_loader, device)
# print(f"Mean IoU: {mean_iou:.4f}")
```


