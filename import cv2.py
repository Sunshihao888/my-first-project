import cv2
import numpy as np
import matplotlib.pyplot as plt
from utils import display_image, create_blend_mask

class ImageStitcher:
    def __init__(self, feature_type='SIFT', blend_method='linear', show_steps=False):
        """
        初始化图像拼接器
        
        参数:
            feature_type: 特征检测算法 ('SIFT', 'ORB', 'SURF')
            blend_method: 图像融合方法 ('simple', 'linear', 'multiband')
            show_steps: 是否显示处理过程
        """
        self.feature_type = feature_type
        self.blend_method = blend_method
        self.show_steps = show_steps
        self.feature_detector = self._create_feature_detector()
        
    def _create_feature_detector(self):
        """创建特征检测器"""
        if self.feature_type == 'SIFT':
            return cv2.SIFT_create()
        elif self.feature_type == 'ORB':
            return cv2.ORB_create()
        elif self.feature_type == 'SURF':
            return cv2.xfeatures2d.SURF_create(400)  # 可能需要contrib模块
        else:
            raise ValueError(f"不支持的特征类型: {self.feature_type}")
    
    def detect_and_compute(self, image):
        """检测特征点并计算描述符"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.feature_detector.detectAndCompute(gray, None)
        return keypoints, descriptors
    
    def match_features(self, desc1, desc2, ratio_thresh=0.75):
        """匹配特征点"""
        if desc1 is None or desc2 is None:
            return []
            
        # 使用FLANN匹配器（对于SIFT/SURF）
        if self.feature_type in ['SIFT', 'SURF']:
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            matches = flann.knnMatch(desc1, desc2, k=2)
        else:  # 对于ORB使用BFMatcher
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = bf.knnMatch(desc1, desc2, k=2)
        
        # 应用Lowe's ratio test筛选优质匹配
        good_matches = []
        for m, n in matches:
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)
                
        return good_matches
    
    def find_homography(self, kp1, kp2, matches, reproj_thresh=4.0):
        """计算单应性矩阵"""
        if len(matches) < 4:
            return None, []
            
        # 提取匹配点对
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        
        # 使用RANSAC算法计算单应性矩阵
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, reproj_thresh)
        
        # 筛选内点（正确的匹配）
        inlier_matches = [matches[i] for i in range(len(matches)) if mask[i] == 1]
        
        return H, inlier_matches
    
    def warp_images(self, img1, img2, H):
        """对图像进行透视变换并拼接"""
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        
        # 获取变换后图像的角点
        corners1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
        corners2 = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
        warped_corners2 = cv2.perspectiveTransform(corners2, H)
        
        # 合并角点
        all_corners = np.concatenate((corners1, warped_corners2), axis=0)
        
        # 计算输出图像的尺寸
        [xmin, ymin] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
        [xmax, ymax] = np.int32(all_corners.max(axis=0).ravel() + 0.5)
        
        # 计算平移变换
        translation_dist = [-xmin, -ymin]
        H_translation = np.array([[1, 0, translation_dist[0]], 
                                 [0, 1, translation_dist[1]], 
                                 [0, 0, 1]])
        
        # 应用变换
        output_width = int(xmax - xmin)
        output_height = int(ymax - ymin)
        
        warped_img2 = cv2.warpPerspective(img2, H_translation.dot(H), 
                                         (output_width, output_height))
        warped_img1 = cv2.warpPerspective(img1, H_translation, 
                                         (output_width, output_height))
        
        return warped_img1, warped_img2, translation_dist
    
    def blend_images(self, img1, img2, method='linear'):
        """融合两张图像"""
        if method == 'simple':
            # 简单覆盖：img2覆盖img1
            result = img1.copy()
            mask = (img2 != 0).any(axis=2)
            result[mask] = img2[mask]
            
        elif method == 'linear':
            # 线性渐变融合
            result, _ = create_blend_mask(img1, img2)
            
        elif method == 'multiband':
            # 多频段融合（简化版）
            result = self.multiband_blend(img1, img2)
            
        else:
            raise ValueError(f"不支持的融合方法: {method}")
            
        return result
    
    def multiband_blend(self, img1, img2, num_bands=4):
        """简化的多频段融合"""
        # 创建重叠区域掩码
        mask1 = (img1 != 0).any(axis=2)
        mask2 = (img2 != 0).any(axis=2)
        overlap = mask1 & mask2
        
        if not overlap.any():
            return self.blend_images(img1, img2, 'simple')
        
        # 计算距离变换作为权重
        dist1 = cv2.distanceTransform(np.uint8(mask1), cv2.DIST_L2, 5)
        dist2 = cv2.distanceTransform(np.uint8(mask2), cv2.DIST_L2, 5)
        
        # 归一化权重
        total_dist = dist1 + dist2
        total_dist[total_dist == 0] = 1  # 避免除零
        weight1 = dist1 / total_dist
        weight2 = dist2 / total_dist
        
        # 应用权重融合
        result = np.zeros_like(img1, dtype=np.float32)
        for i in range(3):  # 对每个颜色通道
            result[:, :, i] = img1[:, :, i].astype(np.float32) * weight1 + \
                             img2[:, :, i].astype(np.float32) * weight2
        
        # 处理非重叠区域
        non_overlap = ~overlap
        result[non_overlap & mask1] = img1[non_overlap & mask1]
        result[non_overlap & mask2] = img2[non_overlap & mask2]
        
        return np.uint8(result)
    
    def stitch_pair(self, img1, img2):
        """拼接两张图像"""
        # 1. 特征检测
        kp1, desc1 = self.detect_and_compute(img1)
        kp2, desc2 = self.detect_and_compute(img2)
        
        if self.show_steps:
            img_kp1 = cv2.drawKeypoints(img1, kp1, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
            img_kp2 = cv2.drawKeypoints(img2, kp2, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
            display_image("特征点 - 图像1", img_kp1)
            display_image("特征点 - 图像2", img_kp2)
        
        # 2. 特征匹配
        matches = self.match_features(desc1, desc2)
        
        if self.show_steps and len(matches) > 0:
            img_matches = cv2.drawMatches(img1, kp1, img2, kp2, matches, None, 
                                         flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            display_image("特征匹配", img_matches)
        
        if len(matches) < 10:
            print("警告: 匹配点数量不足，尝试直接拼接")
            # 尝试简单的平移拼接
            h1, w1 = img1.shape[:2]
            h2, w2 = img2.shape[:2]
            result = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
            result[:h1, :w1] = img1
            result[:h2, w1:w1+w2] = img2
            return result, {'matches': len(matches), 'inliers': 0}
        
        # 3. 计算单应性矩阵
        H, inlier_matches = self.find_homography(kp1, kp2, matches)
        
        if H is None:
            print("错误: 无法计算单应性矩阵")
            return None, {'matches': len(matches), 'inliers': 0}
        
        if self.show_steps and len(inlier_matches) > 0:
            img_inliers = cv2.drawMatches(img1, kp1, img2, kp2, inlier_matches, None,
                                         flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            display_image("RANSAC内点匹配", img_inliers)
        
        # 4. 图像扭曲
        warped_img1, warped_img2, translation = self.warp_images(img1, img2, H)
        
        if self.show_steps:
            display_image("扭曲后的图像1", warped_img1)
            display_image("扭曲后的图像2", warped_img2)
        
        # 5. 图像融合
        result = self.blend_images(warped_img1, warped_img2, self.blend_method)
        
        debug_info = {
            'matches': len(matches),
            'inliers': len(inlier_matches),
            'homography': H,
            'translation': translation
        }
        
        return result, debug_info
    
    def stitch(self, images):
        """拼接多张图像"""
        if len(images) == 0:
            return None, {}
        elif len(images) == 1:
            return images[0], {}
        
        # 从左到右依次拼接
        result = images[0]
        debug_info_list = []
        
        for i in range(1, len(images)):
            print(f"正在拼接图像 {i+1}/{len(images)}...")
            next_img = images[i]
            
            result, debug_info = self.stitch_pair(result, next_img)
            if result is None:
                print(f"拼接图像 {i+1} 时失败")
                return None, {}
                
            debug_info_list.append(debug_info)
            
            if self.show_steps:
                display_image(f"中间结果 {i+1}", result)
        
        # 汇总调试信息
        total_matches = sum(info.get('matches', 0) for info in debug_info_list)
        total_inliers = sum(info.get('inliers', 0) for info in debug_info_list)
        
        final_debug_info = {
            'total_images': len(images),
            'total_matches': total_matches,
            'total_inliers': total_inliers,
            'stitching_steps': debug_info_list
        }
        
        return result, final_debug_info