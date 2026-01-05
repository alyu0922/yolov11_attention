# YOLOv11 + Attention 機制在 VisDrone 數據集上的物件檢測項目報告（非正式）

## 研究目的

我希望透過親自動手實作這個 side project，能夠更深入地理解 YOLO 物件偵測模型的運作原理、架構設計與訓練流程，並同時提升自己在機器學習與電腦視覺領域的實務經驗與專業知識。

具體而言，從最初的 YOLOv1 到目前最新的 YOLOv11（或未來版本），每一次迭代都在準確率、速度與部署便利性上持續進步。透過這個專案，我將從頭開始搭建完整的物件偵測管線，包括資料收集與標註、模型選型與改進、訓練策略優化、效能評估，以及最終的模型部署與應用。這不僅能讓我熟悉 YOLO 的核心概念，還能實際體驗到超參數調整、資料增強技巧、轉移學習等機器學習實務中的關鍵環節。

此外，這個 side project 也將幫助我培養端到端的專案管理能力：從問題定義、技術選型、程式碼實作、除錯優化，到成果展示與撰寫技術報告。過程中，我預計會遇到許多常見的挑戰，例如小物件偵測效果不佳、類別不平衡、過擬合或推理速度瓶頸等，這些實戰經驗將大幅補足學校課程或線上教學中較缺乏的「動手實作」部分，讓我對電腦視覺與深度學習有更立體且深刻的體悟。

最終，完成這個專案後，我不僅能擁有自己的物件偵測模型作品集，還能將學到的知識應用到未來的職涯發展或更進階的研究中，例如目標追蹤、多模態融合或邊緣設備部署等方向。透過這段親自實作的歷程，我相信能在機器學習的道路上走得更穩、更遠。



## 研究記錄![]()

### 2025/12/1 - 2025/12/6:

我開始根據ultralytics說明摸索如何建立一個模型。並且根據參考CBAM結構、PixelUnshuffle和Inception概念，製作幾個自定義function。

![自定義function](/images/tast_1/tast_1_custom_function_1.png)

簡單而言 SpaceToDepth 就是把特徵圖的 H、W 降低，同時把資訊「搬到」通道 C 裡； MultiScaleInception 就是同一個輸入特徵同時走不同卷積核大小，最後concat起來再融合； CustomAttention 就是先做Channel Attention，再做Spatial Attention，最後乘回原特徵做加權。

#### 結果：

![cmd_results](/images/tast_1/tast_1_cmd_results.png)
![BoxF1_curve](/images/tast_1/tast_1_BoxF1_curve.png)
![BoxPR_curve](/images/tast_1/tast_1_BoxPR_curve.png)
![labels](/images/tast_1/tast_1_labels.jpg)
![results](/images/tast_1/tast_1_results.png)

我跑的主要目的是測試訓練時間，成績可以忽略。但訓練時間確實過長。

==============================================

### 2025/12/7 - 2025/12/8:

我發現有可能我的模型是用cpu來訓練所以才這麼慢，所以我改採用cuda gpu來訓練。

#### 結果：

![cmd](/images/tast_2/tast_2_cmd.png)

訓練時間依舊緩慢。

==============================================

### 2025/12/9 - 2025/12/17:

我開始換個思路，有可能是我一開始太貪心，加了幾個自定義function。我開始嘗試刪除或替代一下我的自定義function，看看是不是因為我的自定義function導致模型訓練時間過長。

#### 結果：

![cmd_results](/images/tast_3/tast_3_cmd_results.png)
![BoxF1_curve](/images/tast_3/tast_3_BoxF1_curve.png)
![BoxPR_curve](/images/tast_3/tast_3_BoxPR_curve.png)
![labels](/images/tast_3/tast_3_labels.jpg)
![results](/images/tast_3/tast_3_results.png)

然而結果依舊緩慢並且非常低效

==============================================

### 2025/12/22 - 2025/12/25:

在休息了幾天後，我發現還有另外一種方法可以做資料處理——直接在yolo裡面讀資料庫。

![data.yaml](/images/tast_4/tast_4_data.png)
![py](/images/tast_4/tast_4_py.png)

簡單而言，我在 data.yaml 中直接載入預訓練模型權重，並且YOLO會從這個YAML讀訓練/驗證圖片路徑、類別數量、類別名稱。

#### 結果：

![BoxF1_curve](/images/tast_4/tast_4_BoxF1_curve.png)
![BoxPR_curve](/images/tast_4/tast_4_BoxPR_curve.png)
![results](/images/tast_4/tast_4_results.png)

我跑的主要目的是測試訓練時間，成績可以忽略。而訓練時間確實加快許多。

==============================================

### 2025/12/26:

在知道這方法可行後，我在batch里加大到32，嘗試可不可以再快點，並且使用yolo11s來取代yolo11n。

![py](/images/tast_5/tast_5_py.png)

#### 結果：

![BoxF1_curve](/images/tast_5/tast_5_BoxF1_curve.png)
![BoxPR_curve](/images/tast_5/tast_5_BoxPR_curve.png)
![confusion_matrix](/images/tast_5/tast_5_confusion_matrix.png)
![confusion_matrix_normalized](/images/tast_5/tast_5_confusion_matrix_normalized.png)
![results](/images/tast_5/tast_5_results.png)

確實加快，且準確率增加

==============================================

### 2025/12/27:

我開始嘗試加大訓練量到100，並且刪除無用的worker。除此之外,由於資料的不平均，我還在資料增強方面做了：類別loss權重 cls=1.0 、拼接增強 mosaic=1.0 、影像混合 mixup=0.5 、物件貼上 copy_paste=0.3 、HSV 色彩擾動 hsv_h=0.015 hsv_s=0.7 hsv_v=0.4。

![py](/images/tast_6/tast_6_py.png)

#### 結果：

![cmd_results](/images/tast_6/tast_6_cmd_results.png)
![BoxF1_curve](/images/tast_6/tast_6_BoxF1_curve.png)
![BoxPR_curve](/images/tast_6/tast_6_BoxPR_curve.png)
![confusion_matrix](/images/tast_6/tast_6_confusion_matrix.png)
![confusion_matrix_normalized](/images/tast_6/tast_6_confusion_matrix_normalized.png)
![results](/images/tast_6/tast_6_results.png)

就結果而言，準確率並沒有增加多少。

==============================================

### 2025/12/30:

吸取之前的經驗，我開始嘗試動attention的東西。然而我電腦的ram有限，無法支持再大的運行。故此我調低了 mosaic=0.5 、 mixup=0.3 、 copy_paste=0.1，並且開啟了 amp=True 以增加訓練速度。同時我在attention方面增加 C2PSA 這個注意力模組，我本想加多幾個，但奈何ram不夠，要麼爆記憶體要麼訓練時間壟長。在另一方面我引入了固定隨機種子 seed_everything ，這會隨機augmentation、weight initialization、dataloader shuffle，代表同一份程式多跑結果一致。 torch.cuda.empty_cache 則是用於手動清空 CUDA cache。

![py](/images/tast_7/tast_7_py.png)
![custom.yaml](/images/tast_7/tast_7_custom.png)

#### 結果：

![cmd_results](/images/tast_7/tast_7_cmd_results.png)
![BoxF1_curve](/images/tast_7/tast_7_BoxF1_curve.png)
![BoxPR_curve](/images/tast_7/tast_7_BoxPR_curve.png)
![confusion_matrix](/images/tast_7/tast_7_confusion_matrix.png)
![confusion_matrix_normalized](/images/tast_7/tast_7_confusion_matrix_normalized.png)
![results](/images/tast_7/tast_7_results.png)
