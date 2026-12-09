import os
import glob
import numpy as np

def calculate_waveform_psnr(gt, pred, mask=None):
    """
    严格对应 eval.py 中的 _safe_psnr 函数逻辑
    """
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)

    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if not np.any(mask):
            return float("nan")
        gt_eval = gt[mask]
        pred_eval = pred[mask]
    else:
        gt_eval = gt.reshape(-1)
        pred_eval = pred.reshape(-1)

    if gt_eval.size == 0:
        return float("nan")

    # 对 Mask 内的所有有效波形数据计算均方误差
    mse = np.mean((gt_eval - pred_eval) ** 2)
    
    # 动态获取真值和预测值在有效区域内的最大峰值
    max_val = max(float(np.max(gt_eval)), float(np.max(pred_eval)), 1e-8)
    
    # 计算 PSNR
    psnr = float(20.0 * np.log10(max_val / np.sqrt(mse + 1e-12)))
    return psnr

def main():
    # 1. 设置目标文件夹路径
    dir_path = "/work/runrong/code/transientangelo/exp/transient-neuralangelo-captured-ours-mosquitonet_net_plasticbox_ten_views_sc001_occ0001/ours-mosquitonet_net_plasticbox_ten_views_sc001_occ0001-10-views@20260506-201338/save/it30000-test"
    
    # 2. 获取所有的 gt 文件
    gt_pattern = os.path.join(dir_path, "*_gt_transient_array.npy")
    gt_files = glob.glob(gt_pattern)
    
    if not gt_files:
        print(f"在目录下没有找到任何匹配的 *_gt_transient_array.npy 文件！\n请检查路径: {dir_path}")
        return
        
    print(f"找到了 {len(gt_files)} 个 GT 文件，开始逐个计算...\n")
    print("-" * 50)
    
    psnr_list = []
    
    # 3. 遍历每一个 GT 文件，寻找对应的预测文件并计算 PSNR
    for gt_path in sorted(gt_files):
        basename = os.path.basename(gt_path)
        # 提取文件前缀，例如 "2_gt_transient_array.npy" -> 前缀为 "2"
        prefix = basename.replace("_gt_transient_array.npy", "")
        
        # 兼容你的描述：查找预测文件（包含 _tansient_ 或 _transient_）
        pred_path_1 = os.path.join(dir_path, f"{prefix}_tansient_array.npy")
        pred_path_2 = os.path.join(dir_path, f"{prefix}_transient_array.npy")
        
        if os.path.exists(pred_path_1):
            pred_path = pred_path_1
        elif os.path.exists(pred_path_2):
            pred_path = pred_path_2
        else:
            print(f"[警告] 找不到前缀 {prefix} 对应的预测文件！已跳过...")
            continue
            
        # 读取数据
        gt_array = np.load(gt_path).astype(np.float32)
        pred_array = np.load(pred_path).astype(np.float32)
        
        if gt_array.shape != pred_array.shape:
            print(f"[警告] 前缀 {prefix} 的 GT 和 Pred 维度不匹配！GT: {gt_array.shape}, Pred: {pred_array.shape}。已跳过...")
            continue
            
        H, W = gt_array.shape[0], gt_array.shape[1]
        
        # 4. 严格按照 eval.py 取通道 0 
        gt_hist_1 = gt_array[..., 0]
        pred_hist_1 = pred_array[..., 0]
        
        # 5. 构造掩码 Masks
        valid_mask = np.ones((H, W), dtype=bool)
        gt_intensity = gt_hist_1.sum(axis=-1)
        signal_mask = gt_intensity > 0
        meas_peak_mask = np.max(gt_hist_1, axis=-1) > 0.0
        
        metric_mask = valid_mask & signal_mask & meas_peak_mask
        
        # 6. 计算这一对文件的 Waveform PSNR
        psnr = calculate_waveform_psnr(gt_hist_1, pred_hist_1, mask=metric_mask)
        
        if not np.isnan(psnr):
            psnr_list.append(psnr)
            print(f"图像 [{prefix:>3}] -> 波形 PSNR: {psnr:7.4f} dB  | (有效像素占比: {metric_mask.mean()*100:5.2f}%)")
        else:
            print(f"图像 [{prefix:>3}] -> 波形 PSNR: NaN (Mask下无有效像素)")

    # 7. 汇总计算平均 PSNR
    print("-" * 50)
    if psnr_list:
        avg_psnr = np.mean(psnr_list)
        print(f"共成功计算了 {len(psnr_list)} 对文件。")
        print(f"【最终结果】平均 Transient Waveform PSNR: {avg_psnr:.4f} dB")
    else:
        print("未成功计算出任何有效 PSNR 值。")
    print("=" * 50)

if __name__ == "__main__":
    main()