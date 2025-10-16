"""
将大图切分成小块，方便模型推理

使用方式
python crop_images.py --image_dir xxx --output_dir xxx --crop_size 640 640 --stride 520 [--padding]

参数：
--image_dir: 输入图像目录
--output_dir: 输出图像目录
--crop_size: 切块大小，两个值，分别表示切块的宽度和高度
--stride: 切块步长
--padding: 是否填充，可选项，默认不填充

方法：
1. 递归式地读取输入图像目录及其子目录下的所有图像
2. 以滑动窗口的方式，对每个图像进行切块，窗口大小为--crop_size，步长为--stride
3. 当窗口超出图像边界时，如果--padding为True，则填充窗口至--crop_size，否则只保留窗口内的图像
4. 将切块后的图像保存到输出图像目录下，每个切块的命名规则为"[image_name]_crop_[x]_[y].jpg"
   其中image_name为原图像文件名，x和y为切块时，滑动窗口的左上角在原图中的坐标（整数像素坐标）

注：输出目录下，图像不会保持原目录当中的路径结构，因此需要确保原图像目录当中不存在分布于不同子目录的相同命名图像，否则输出结果会互相覆盖

code prompt: 在计算滑动窗口切块时，可以适当采用生成坐标网格点的方式，以并行计算的方法来提升计算效率
"""

import argparse
import os
import signal
import sys
import threading
from PIL import Image
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import cpu_count
from tqdm import tqdm

from utils import get_image_files

# 全局变量控制程序执行
interrupted = False
progress_bar = None
lock = threading.Lock()


def signal_handler(signum, frame):
    """信号处理函数"""
    global interrupted, progress_bar
    with lock:
        if progress_bar:
            progress_bar.close()
        print(f"\n收到中断信号 ({signum})，正在安全退出...")
        interrupted = True
        sys.exit(130)  # 130 是 Ctrl+C 的标准退出码


def generate_crop_coordinates(image_width, image_height, crop_width, crop_height, stride):
    """生成切块坐标网格点"""
    coordinates = []
    
    # 计算x和y方向的步数
    x_steps = (image_width - crop_width) // stride + 1
    y_steps = (image_height - crop_height) // stride + 1
    
    # 生成所有可能的坐标点
    for y in range(y_steps):
        for x in range(x_steps):
            x_start = x * stride
            y_start = y * stride
            x_end = x_start + crop_width
            y_end = y_start + crop_height
            
            # 确保不超出图像边界
            if x_end <= image_width and y_end <= image_height:
                coordinates.append((x_start, y_start, x_end, y_end))
    
    return coordinates


def crop_image_at_coordinates(image, coordinates, crop_width, crop_height, padding=False):
    """在指定坐标处切块图像"""
    x_start, y_start, x_end, y_end = coordinates
    
    # 提取切块
    crop = image.crop((x_start, y_start, x_end, y_end))
    
    # 如果需要填充且切块尺寸不足
    if padding and (crop.width < crop_width or crop.height < crop_height):
        # 创建目标尺寸的白色背景
        padded_crop = Image.new('RGB', (crop_width, crop_height), (255, 255, 255))
        # 将原切块粘贴到左上角
        padded_crop.paste(crop, (0, 0))
        crop = padded_crop
    
    return crop


def process_single_image(image_path, output_dir, crop_width, crop_height, stride, padding=False):
    """处理单个图像文件"""
    global interrupted, progress_bar, lock
    
    try:
        # 检查是否被中断
        if interrupted:
            return 0
            
        # 打开图像
        try:
            image = Image.open(image_path)
            image_width, image_height = image.size
        except Exception as e:
            # 显示警告信息，允许打断进度条
            with lock:
                if progress_bar:
                    progress_bar.write(f"警告: 无法打开图像 {image_path}: {e}")
            return 0
        
        # 获取图像文件名（不含扩展名）
        image_name = Path(image_path).stem
        
        # 生成切块坐标
        coordinates = generate_crop_coordinates(image_width, image_height, crop_width, crop_height, stride)
        
        # 处理每个切块
        for i, (x_start, y_start, x_end, y_end) in enumerate(coordinates):
            # 检查是否被中断
            if interrupted:
                return i
                
            # 切块
            crop = crop_image_at_coordinates(image, (x_start, y_start, x_end, y_end), crop_width, crop_height, padding)
            
            # 保存切块
            try:
                crop_filename = f"{image_name}_crop_{x_start}_{y_start}.jpg"
                crop_path = os.path.join(output_dir, crop_filename)
                crop.save(crop_path, 'JPEG', quality=95)
            except Exception as e:
                # 显示警告信息，允许打断进度条
                with lock:
                    if progress_bar:
                        progress_bar.write(f"警告: 保存切块失败 {crop_filename}: {e}")
                continue
        
        # 更新进度条
        with lock:
            if progress_bar and not interrupted:
                progress_bar.update(1)
        
        return len(coordinates)
        
    except KeyboardInterrupt:
        interrupted = True
        return 0
    except Exception as e:
        # 显示错误信息，允许打断进度条
        with lock:
            if progress_bar:
                progress_bar.write(f"错误: 处理图像 {image_path} 时出错: {e}")
        return 0


def main():
    global interrupted, progress_bar
    
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    parser = argparse.ArgumentParser(description='将大图切分成小块，方便SAM模型推理')
    parser.add_argument('--image_dir', required=True, help='输入图像目录')
    parser.add_argument('--output_dir', required=True, help='输出图像目录')
    parser.add_argument('--crop_size', nargs=2, type=int, default=[640, 640], help='切块大小，两个值，分别表示切块的宽度和高度')
    parser.add_argument('--stride', type=int, default=520, help='切块步长')
    parser.add_argument('--padding', action='store_true', help='是否填充，可选项，默认不填充')
    
    args = parser.parse_args()
    
    # 验证输入目录
    if not os.path.exists(args.image_dir):
        print(f"错误: 输入目录 {args.image_dir} 不存在")
        return
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 获取所有图像文件
    image_files = get_image_files(args.image_dir)
    if not image_files:
        print(f"在目录 {args.image_dir} 中未找到图像文件")
        return
    
    print(f"找到 {len(image_files)} 个图像文件")
    print(f"切块大小: {args.crop_size[0]}x{args.crop_size[1]}")
    print(f"步长: {args.stride}")
    print(f"填充: {'是' if args.padding else '否'}")
    print("开始处理...")
    
    # 使用多线程并行处理图像
    crop_width, crop_height = args.crop_size
    total_crops = 0
    
    # 获取CPU核心数，设置合适的线程数
    max_workers = min(cpu_count(), len(image_files))
    
    # 创建进度条
    progress_bar = tqdm(total=len(image_files), desc="处理图像", unit="张", 
                       bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]',
                       dynamic_ncols=True, leave=True)
    
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_image = {
                executor.submit(
                    process_single_image, 
                    image_path, 
                    args.output_dir, 
                    crop_width, 
                    crop_height, 
                    args.stride, 
                    args.padding
                ): image_path 
                for image_path in image_files
            }
            
            # 收集结果
            for future in as_completed(future_to_image):
                # 检查是否被中断
                if interrupted:
                    # 取消所有未完成的任务
                    for f in future_to_image:
                        f.cancel()
                    break
                    
                image_path = future_to_image[future]
                try:
                    crop_count = future.result()
                    total_crops += crop_count
                except KeyboardInterrupt:
                    interrupted = True
                    break
                except Exception as e:
                    # 显示错误信息，允许打断进度条
                    with lock:
                        if progress_bar:
                            progress_bar.write(f"错误: 处理图像 {image_path} 时发生异常: {e}")
        
        # 关闭进度条
        with lock:
            if progress_bar:
                progress_bar.close()
        
        if interrupted:
            print(f"\n处理被中断!")
            print(f"已生成 {total_crops} 个切块")
            print(f"输出目录: {args.output_dir}")
        else:
            print(f"\n处理完成!")
            print(f"总共生成了 {total_crops} 个切块")
            print(f"输出目录: {args.output_dir}")
            
    except KeyboardInterrupt:
        with lock:
            if progress_bar:
                progress_bar.close()
        print(f"\n程序被中断!")
        print(f"已生成 {total_crops} 个切块")
        print(f"输出目录: {args.output_dir}")
        sys.exit(130)


if __name__ == "__main__":
    main()