#!/usr/bin/env python3
"""
测试图像拼接功能
"""

import cv2
import numpy as np
from image_stitching import ImageStitcher
from utils import display_image, save_image

def create_sample_images():
    """创建测试图像"""
    # 创建两张有重叠区域的简单测试图像
    img1 = np.zeros((300, 400, 3), dtype=np.uint8)
    img2 = np.zeros((300, 400, 3), dtype=np.uint8)
    
    # 在第一张图像上画一些图案
    cv2.rectangle(img1, (50, 50), (200, 150), (255, 0, 0), -1)
    cv2.circle(img1, (300, 100), 40, (0, 255, 0), -1)
    
    # 在第二张图像上画重叠的图案（模拟平移）
    cv2.rectangle(img2, (150, 50), (300, 150), (0, 0, 255), -1)
    cv2.circle(img2, (100, 100), 40, (255, 255, 0), -1)
    
    return [img1, img2]

def test_basic_stitching():
    """测试基本拼接功能"""
    print("=== 测试基本图像拼接 ===")
    
    # 创建测试图像
    images = create_sample_images()
    
    # 创建拼接器
    stitcher = ImageStitcher(feature_type='ORB', show_steps=True)
    
    # 执行拼接
    result, debug_info = stitcher.stitch(images)
    
    if result is not None:
        print("拼接成功!")
        print(f"调试信息: {debug_info}")
        
        # 显示结果
        display_image("拼接结果", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        # 保存结果
        save_image(result, "test_result.jpg")
    else:
        print("拼接失败!")

if __name__ == "__main__":
    test_basic_stitching()