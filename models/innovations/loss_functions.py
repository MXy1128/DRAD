import torch
import numpy as np


def loss_fn(recon_dev, deviation_comp, mu, logvar, model, lambda_tc=1e-3, kl_weight=0.1):
    """计算损失函数，包含重构损失、KL损失和时序一致性损失"""
    recon_loss = ((recon_dev - deviation_comp) ** 2).mean()
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    tc_loss = 0.0

    # 时序一致性损失
    if model.use_residual and model.use_tc:
        normal_comp = model.intermediate_results["normal_comp"]
        batch_size, seq_len, _ = normal_comp.shape

        # 1. 局部平滑约束
        local_smooth = ((normal_comp[:, 1:] - normal_comp[:, :-1]) ** 2).mean() * 0.5

        # 2. 周期平滑约束
        cycle_smooth = 0.0
        cycle_len = model.cycle_len
        if seq_len > cycle_len:
            cycle_smooth = (
                (normal_comp[:, cycle_len:] - normal_comp[:, :-cycle_len]) ** 2
            ).mean()

        tc_loss = local_smooth + cycle_smooth

    total_loss = recon_loss + kl_weight * kl_loss + lambda_tc * tc_loss
    return total_loss, {
        "recon_loss": recon_loss.item(),
        "kl_loss": kl_loss.item(),
        "tc_loss": tc_loss.item() if hasattr(tc_loss, 'item') else tc_loss
    }


def train(
    model,
    loaders,
    device,
    epochs=100,
    lambda_tc=1e-3,
    kl_weight=0.1,
    lr=1e-3,
    early_patience=7,
    early_tol=1e-4,
    min_epochs=10,
    model_name="RA_BiGRU_VAE",
):
    """训练模型，包含创新点的实现"""
    import torch.optim as optim
    import logging

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    best_train_loss = float('inf')
    best_state = None
    wait = 0
    loss_log = {
        "train_loss": [],
        "val_loss": [],
        "train_recon_loss": [],
        "val_recon_loss": [],
        "train_kl_loss": [],
        "val_kl_loss": [],
        "train_tc_loss": [],
        "val_tc_loss": []
    }

    for ep in range(1, epochs + 1):
        model.train()
        train_total_loss = []
        train_recon = []
        train_kl = []
        train_tc = []

        for x, _ in loaders["train"]:
            x = x.to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(x)
            deviation_comp = model.intermediate_results.get("deviation_comp", x)
            total_loss, loss_components = loss_fn(
                model.intermediate_results["recon_dev"],
                deviation_comp,
                mu, logvar, model,
                lambda_tc=lambda_tc,
                kl_weight=kl_weight
            )

            total_loss.backward()
            optimizer.step()

            train_total_loss.append(total_loss.item())
            train_recon.append(loss_components["recon_loss"])
            train_kl.append(loss_components["kl_loss"])
            train_tc.append(loss_components["tc_loss"])

        model.eval()
        val_total_loss = []
        val_recon = []
        val_kl = []
        val_tc = []

        with torch.no_grad():
            for x, _ in loaders["val"]:
                x = x.to(device)
                recon, mu, logvar = model(x)
                deviation_comp = model.intermediate_results.get("deviation_comp", x)
                total_loss, loss_components = loss_fn(
                    model.intermediate_results["recon_dev"],
                    deviation_comp,
                    mu, logvar, model,
                    lambda_tc=lambda_tc,
                    kl_weight=kl_weight
                )
                val_total_loss.append(total_loss.item())
                val_recon.append(loss_components["recon_loss"])
                val_kl.append(loss_components["kl_loss"])
                val_tc.append(loss_components["tc_loss"])

        avg_train_loss = np.mean(train_total_loss)
        avg_val_loss = np.mean(val_total_loss)
        avg_train_recon = np.mean(train_recon)
        avg_val_recon = np.mean(val_recon)
        avg_train_kl = np.mean(train_kl)
        avg_val_kl = np.mean(val_kl)
        avg_train_tc = np.mean(train_tc)
        avg_val_tc = np.mean(val_tc)
        
        loss_log["train_loss"].append(avg_train_loss)
        loss_log["val_loss"].append(avg_val_loss)
        loss_log["train_recon_loss"].append(avg_train_recon)
        loss_log["val_recon_loss"].append(avg_val_recon)
        loss_log["train_kl_loss"].append(avg_train_kl)
        loss_log["val_kl_loss"].append(avg_val_kl)
        loss_log["train_tc_loss"].append(avg_train_tc)
        loss_log["val_tc_loss"].append(avg_val_tc)
        
        logger = logging.getLogger("main")
        logger.info(f"{model_name} | Epoch {ep}/{epochs} | Train Loss={avg_train_loss:.6f}")

        if avg_train_loss < best_train_loss - early_tol:
            best_train_loss = avg_train_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
            torch.save(best_state, "best_ra_bi_gru_vae_adapted.pth")
            np.save("loss_log_adapted.npy", loss_log)
        else:
            wait += 1

        if early_patience is not None and ep >= min_epochs and wait >= early_patience:
            break

    # 恢复训练损失最优的权重，再返回训练日志
    if best_state is not None:
        model.load_state_dict(best_state)
    return loss_log


def evaluate(model, loader, device):
    """评估模型，计算异常评分和收集可视化数据"""
    import numpy as np
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

    model.eval()
    anomaly_scores = []
    true_labels = []
    vis_data = {
        "normal_comp": [],
        "deviation_comp": [],
        "recon_dev": [],
        "scale_weights": [],
        "attn_weights": []
    }

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            recon, mu, logvar = model(x)
            intermediate = model.intermediate_results

            # 计算异常评分
            deviation_comp = intermediate.get("deviation_comp", x)
            recon_dev = intermediate["recon_dev"]
            recon_error = ((recon_dev - deviation_comp) ** 2).mean(dim=(1, 2))
            kl_term = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
            score = recon_error + kl_term

            anomaly_scores.extend(score.cpu().numpy())
            true_labels.extend(y.numpy().flatten())

            # 收集可视化数据 - 确保所有键都有数据
            vis_data["normal_comp"].extend(intermediate["normal_comp"].cpu().numpy())
            vis_data["deviation_comp"].extend(deviation_comp.cpu().numpy())
            vis_data["recon_dev"].extend(recon_dev.cpu().numpy())
            vis_data["scale_weights"].extend(intermediate["scale_weights"].cpu().numpy())
            vis_data["attn_weights"].extend(intermediate["attn_weights"].cpu().numpy())

    anomaly_scores = np.array(anomaly_scores)
    true_labels = np.array(true_labels)

    # 处理NaN值
    valid_mask = ~np.isnan(anomaly_scores) & ~np.isnan(true_labels)
    if not np.any(valid_mask):
        # 如果所有样本都是无效的，返回默认值
        metrics = {
            "ROC_AUC": 0.5,
            "PR_AUC": 0.5,
            "Best_F1": 0.0,
            "Best_F2": 0.0,
            "Best_Precision": 0.0,
            "Best_Recall": 0.0,
            "Best_Threshold": 0.0
        }
        # 确保vis_data不为空
        if not vis_data["normal_comp"]:
            # 创建默认数据结构
            dummy_data = np.zeros((1, model.seq_len, model.input_dim))
            for key in vis_data:
                vis_data[key] = [dummy_data]
        return metrics, true_labels, anomaly_scores, vis_data
    
    # 过滤掉无效样本
    filtered_scores = anomaly_scores[valid_mask]
    filtered_labels = true_labels[valid_mask]

    # 确保vis_data不为空
    if not vis_data["normal_comp"]:
        # 创建默认数据结构
        dummy_data = np.zeros((1, model.seq_len, model.input_dim))
        for key in vis_data:
            vis_data[key] = [dummy_data]

    # 计算评估指标
    roc_auc = roc_auc_score(filtered_labels, filtered_scores)
    pr_auc = average_precision_score(filtered_labels, filtered_scores)
    precision, recall, thresholds = precision_recall_curve(filtered_labels, filtered_scores)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
    # 计算F2分数
    beta = 2
    f2_scores = (1 + beta**2) * precision * recall / (beta**2 * precision + recall + 1e-8)
    best_idx = np.argmax(f1_scores[:-1]) if len(f1_scores) > 1 else 0
    best_f2_idx = np.argmax(f2_scores[:-1]) if len(f2_scores) > 1 else 0
    
    # 计算Accuracy
    best_threshold = thresholds[best_idx] if len(thresholds) > best_idx else 0
    predictions = (filtered_scores > best_threshold).astype(int)
    accuracy = np.mean(predictions == filtered_labels)

    metrics = {
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "Accuracy": accuracy,
        "Best_F1": f1_scores[best_idx],
        "Best_F2": f2_scores[best_f2_idx],
        "Best_Precision": precision[best_idx],
        "Best_Recall": recall[best_idx],
        "Best_Threshold": best_threshold
    }

    # 保存可视化数据
    np.save("vis_data.npy", vis_data)

    # 返回扩展结果
    return metrics, true_labels, anomaly_scores, vis_data
