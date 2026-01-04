#!/usr/bin/env python3
"""
全景图像拼接主程序
Panorama Image Stitching Main Program
"""

import argparse
import cv2
import numpy as np
import os
import glob
from image_stitching import ImageStitcher
from utils import display_image, save_image

def main():
    # 参数解析
    parser = argparse.ArgumentParser(description='全景图像拼接')
    parser.add_argument('--image_dir', type=str, required=True, 
                       help='输入图像目录路径')
    parser.add_argument('--output_name', type=str, default='panorama_result.jpg',
                       help='输出全景图名称')
    parser.add_argument('--feature_type', type=str, default='SIFT',
                       choices=['SIFT', 'ORB', 'SURF'], 
                       help='特征检测算法类型')
    parser.add_argument('--show_steps', action='store_true',
                       help='是否显示处理过程中的中间结果')
    parser.add_argument('--blend_method', type=str, default='linear',
                       choices=['simple', 'linear', 'multiband'],
                       help='图像融合方法')
    
    args = parser.parse_args()
    
    # 检查输入目录
    if not os.path.exists(args.image_dir):
        print(f"错误: 目录 {args.image_dir} 不存在")
        return
    
    # 读取图像
    image_paths = glob.glob(os.path.join(args.image_dir, "*.jpg")) + \
                  glob.glob(os.path.join(args.image_dir, "*.png")) + \
                  glob.glob(os.path.join(args.image_dir, "*.jpeg"))
    
    if len(image_paths) < 2:
        print("错误: 需要至少2张图像进行拼接")
        return
    
    # 按文件名排序，确保图像顺序正确
    image_paths.sort()
    print(f"找到 {len(image_paths)} 张图像:")
    for path in image_paths:
        print(f"  - {os.path.basename(path)}")
    
    # 读取图像
    images = []
    for path in image_paths:
        img = cv2.imread(path)
        if img is not None:
            images.append(img)
            print(f"已读取: {os.path.basename(path)}, 尺寸: {img.shape}")
        else:
            print(f"警告: 无法读取图像 {path}")
    
    if len(images) < 2:
        print("错误: 成功读取的图像少于2张")
        return
    
    # 创建拼接器
    stitcher = ImageStitcher(
        feature_type=args.feature_type,
        blend_method=args.blend_method,
        show_steps=args.show_steps
    )
    
    # 执行图像拼接
    print("开始图像拼接...")
    try:
        result, debug_info = stitcher.stitch(images)
        
        if result is not None:
            # 保存结果
            save_image(result, args.output_name)
            print(f"拼接完成! 结果已保存为: {args.output_name}")
            print(f"原始图像数量: {len(images)}")
            print(f"结果图像尺寸: {result.shape}")
            
            # 显示结果
            display_image("拼接结果", result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
        else:
            print("拼接失败!")
            
    except Exception as e:
        print(f"拼接过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()