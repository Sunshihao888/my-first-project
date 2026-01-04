import cv2
import numpy as np
import os

def display_image(title, image, max_size=800):
    """显示图像，自动调整大小"""
    if image is None:
        print(f"错误: 无法显示图像 '{title}'")
        return
    
    h, w = image.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        image_resized = cv2.resize(image, (new_w, new_h))
    else:
        image_resized = image
    
    cv2.imshow(title, image_resized)
    cv2.waitKey(1)  # 短暂等待以确保窗口更新

def save_image(image, filename, quality=95):
    """保存图像"""
    try:
        cv2.imwrite(filename, image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        print(f"图像已保存: {filename}")
    except Exception as e:
        print(f"保存图像失败: {str(e)}")

def create_blend_mask(img1, img2):
    """创建线性融合掩码"""
    # 创建有效像素掩码
    mask1 = (img1 != 0).any(axis=2)
    mask2 = (img2 != 0).any(axis=2)
    
    # 找到重叠区域
    overlap = mask1 & mask2
    
    if not overlap.any():
        # 没有重叠区域，简单覆盖
        result = img1.copy()
        result[mask2] = img2[mask2]
        return result, None
    
    # 计算重叠区域的边界
    overlap_indices = np.where(overlap)
    if len(overlap_indices[0]) == 0:
        min_y, max_y = 0, 0
        min_x, max_x = 0, 0
    else:
        min_y, max_y = np.min(overlap_indices[0]), np.max(overlap_indices[0])
        min_x, max_x = np.min(overlap_indices[1]), np.max(overlap_indices[1])
    
    # 创建权重图
    blend_width = max(max_x - min_x, 1)
    blend_map = np.zeros((img1.shape[0], img1.shape[1]), dtype=np.float32)
    
    for x in range(min_x, max_x + 1):
        if blend_width > 0:
            weight = (x - min_x) / blend_width
            weight = np.clip(weight, 0, 1)
            column_overlap = overlap[:, x]
            if column_overlap.any():
                blend_map[column_overlap, x] = weight
    
    # 应用融合
    result = np.zeros_like(img1, dtype=np.float32)
    for i in range(3):  # 对每个颜色通道
        channel1 = img1[:, :, i].astype(np.float32)
        channel2 = img2[:, :, i].astype(np.float32)
        
        # 在重叠区域使用加权平均
        result_channel = np.where(overlap, 
                               channel1 * (1 - blend_map) + channel2 * blend_map,
                               channel1 + channel2)
        result[:, :, i] = result_channel
    
    # 处理非重叠区域
    result[~overlap & mask1] = img1[~overlap & mask1]
    result[~overlap & mask2] = img2[~overlap & mask2]
    
    return np.uint8(result), blend_map

def load_images_from_dir(directory):
    """从目录加载图像"""
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    images = []
    filenames = []
    
    for filename in sorted(os.listdir(directory)):
        if filename.lower().endswith(supported_formats):
            filepath = os.path.join(directory, filename)
            img = cv2.imread(filepath)
            if img is not None:
                images.append(img)
                filenames.append(filename)
    
    return images, filenames