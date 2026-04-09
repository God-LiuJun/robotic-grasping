# Robotic Grasping 代码修复日志

## 环境设置 (2026年4月9日重新安装)
- **Python版本**: 3.9 (conda虚拟环境，避免系统版本污染)
- **PyTorch**: 2.5.1 CUDA 12.1版本 (通过pip安装，GPU驱动 570.133 完全兼容)
- **系统**: Linux + NVIDIA GeForce MX350 GPU (CUDA检测成功，GPU加速正常)
- **创建方式**: `conda create -n robotic-grasping python=3.9 -y` (干净隔离环境)
- **PyTorch安装**: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121` (参照官网命令)

## 安装过程调试记录

### 1. 环境创建
```bash
# 删除旧环境
conda env remove -n robotic-grasping -y

# 创建新环境
conda create -n robotic-grasping python=3.9 -y
```

### 2. PyTorch安装 (参照官网)
```bash
# 官网推荐命令 (conda方式超时)
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y

# 改用pip安装 (成功)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. 依赖安装
```bash
pip install -r requirements.txt
```

### 4. 验证安装
```bash
# PyTorch验证
python -c "import torch; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda)"

# 输出:
# PyTorch version: 2.5.1
# CUDA available: True
# CUDA version: 12.1

# 项目导入测试
python -c "from inference.grasp_generator import GraspGenerator; print('Import successful')"
```

### 5. 训练测试
```bash
python train_network.py --dataset cornell --dataset-path ~/Downloads/Cornell_Grasp_Dataset/ --description training_final --epochs 2 --batches-per-epoch 5

# 输出确认:
# root : INFO     CUDA detected. Running with GPU acceleration.
# root : INFO     Beginning Epoch 00
# root : INFO     Validating...
# root : INFO     Beginning Epoch 01
# root : INFO     Validating...
```

## 遇到的问题与修复

### 1. NumPy 版本兼容性问题 ✅

**问题**: 代码使用已废弃的 NumPy 类型别名
- `np.int` 已在 NumPy 1.20+ 中移除
- `np.float` 已在 NumPy 1.20+ 中移除

**修复**:
- **文件**: `utils/dataset_processing/grasp.py`
  - 修改5处 `np.int` 为 `int` 或 `np.int64` (第192, 201, 236, 325, 357行)
  - 修改1处 `np.float` 为 `float` (第391行)
- **文件**: `utils/visualisation/gridshow.py`
  - 修改 `img.dtype == np.float` 为 `np.issubdtype(img.dtype, np.floating)` (第24行)

### 2. GraspRectangles 属性访问问题 ✅

**问题**: `GraspRectangles.__getattr__` 只支持方法（callable），不支持属性（@property）访问
- 当代码尝试访问 `gtbbs.center` (属性) 时失败
- 原始代码: `if hasattr(GraspRectangle, attr) and callable(getattr(GraspRectangle, attr))`

**根因**:
- `@property` 装饰器创建的属性对象不是可调用的(not callable)
- 原始代码因此无法识别属性

**修复**:
- **文件**: `utils/dataset_processing/grasp.py` (第37-54行)
- 改进 `__getattr__` 方法:
  - 添加对属性的检查: `isinstance(attr_obj, property)`
  - 对单个对象集合返回单个值(避免不必要的列表)
  - 对多个对象集合返回属性值列表
  - 保留原有的方法代理功能

### 3. Rotation/Zoom 方法中的张量/数组参数问题 ✅

**问题**: `rotate` 和 `zoom` 方法接收来自 PyTorch 数据加载器的 Tensor 对象
- 当 `angle` 是 Tensor 时, `np.cos(-angle)` 返回数组而非标量
- 导致旋转矩阵 `R` 变成3D张量 `(2,2,1)` 而不是 `(2,2)`
- 矩阵乘法失败: `ValueError: shapes (2,2,1) and (2,4) not aligned`

**修复**:
- **文件**: `utils/dataset_processing/grasp.py`
- `rotate` 方法 (第318-343行):
  ```python
  # 确保 angle 是标量
  if hasattr(angle, 'item'):  # torch tensor or numpy 0-d array
      angle = float(angle.item())
  else:
      angle = float(angle)
  ```
- `zoom` 方法 (第361-383行):
  ```python
  # 确保 factor 是标量
  if hasattr(factor, 'item'):  # torch tensor or numpy 0-d array
      factor = float(factor.item())
  else:
      factor = float(factor)
  ```

## 验证测试

成功运行以下命令:
```bash
conda run -n robotic-grasping python train_network.py \
  --dataset cornell \
  --dataset-path ~/Downloads/Cornell_Grasp_Dataset/ \
  --description training_final \
  --epochs 2 --batches-per-epoch 5
```

**输出示例**:
```
root        : INFO     CUDA detected. Running with GPU acceleration.
root        : INFO     Loading Cornell Dataset...
root        : INFO     Dataset size is 885
root        : INFO     Training size: 796
root        : INFO     Validation size: 89
root        : INFO     Beginning Epoch 00
root        : INFO     Validating...
root        : INFO     Beginning Epoch 01
root        : INFO     Validating...
```

## 注意事项

### GPU支持
- 当前环境 CUDA 检测成功，GPU加速正常工作
- PyTorch 2.5.1 + CUDA 12.1 与 NVIDIA GeForce MX350 (驱动 570.133) 完全兼容
- 如果在其他环境中遇到GPU问题，可能需要:
  1. 确保系统安装了 CUDA Toolkit 和 cuDNN
  2. 验证 PyTorch 与驱动程序的兼容性
  3. 在生产环境(如AutoDL)中一般已预配置好

### 数据集要求
- 需要手动下载 Cornell Grasping Dataset
- 原始 `.pcd` 文件需转换为深度图像:
  ```bash
  conda run -n robotic-grasping python -m utils.dataset_processing.generate_cornell_depth <dataset_path>
  ```

## 迁移到 AutoDL 的建议

1. **环境创建**:
   ```bash
   # AutoDL 通常预装 conda，直接创建虚拟环境
   conda create -n robotic-grasping python=3.9 -y
   conda activate robotic-grasping
   ```

2. **PyTorch安装 (参照官网)**:
   ```bash
   # 检查CUDA版本
   nvidia-smi --query-gpu=name,driver_version,cuda_version --format=csv,noheader

   # 根据CUDA版本选择合适的PyTorch安装命令
   # CUDA 12.1: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   # CUDA 11.8: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

3. **依赖安装**:
   ```bash
   pip install -r requirements.txt
   ```

4. **数据准备**:
   - 上传或挂载 Cornell 数据集到合适位置
   - 运行数据预处理脚本

5. **运行训练**:
   ```bash
   conda run -n robotic-grasping python train_network.py \
     --dataset cornell \
     --dataset-path <path_to_dataset> \
     --description <experiment_name> \
     --epochs 30  # 根据需要调整
   ```

6. **可能的环境变量设置** (如遇到兼容性问题):
   ```bash
   export MKL_THREADING_LAYER=GNU  # 避免 MKL/OpenMP 冲突
   export LD_LIBRARY_PATH=/path/to/env/lib:$LD_LIBRARY_PATH
   ```

## 总结

✅ **环境重新安装成功**
- 虚拟环境: `robotic-grasping` (Python 3.9)
- PyTorch: 2.5.1 + CUDA 12.1 (GPU加速正常)
- 所有依赖安装完成
- 代码运行正常，GPU加速工作

✅ **所有兼容性问题已修复**
- NumPy 版本兼容性
- 属性访问代理逻辑
- 张量/数组参数处理

✅ **验证通过**
- 模块导入成功
- 训练管道运行正常
- CUDA GPU加速检测成功

所有修改都包含在 `utils/dataset_processing/grasp.py` 和 `utils/visualisation/gridshow.py` 中，可直接提交或迁移！
