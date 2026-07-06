# per-synapse 到着時刻イベント STDP：GeNN ネイティブ実装 設計書（実装着手可能）

SNN_sim 用 GeNN fork(5.4.0) に、**per-synapse 不均一遅延の「到着時刻」にイベント駆動で走る
重み更新機構**をネイティブ追加する設計。**未決 A〜F すべて確定・touch-point 検証済み ＝
実装着手可能**。関連: `CLAUDE.md`, `/home/tanii/kuroki/SNN_sim/docs/gpu_vs_cpu.md`。

## 目的・スコープ

- **純粋な機能追加**。既存の `synapse_dynamics_code` は削除しない。
- pre スパイクが per-synapse 遅延 `d` 経過後に各シナプスへ到着した瞬間に、per-synapse で
  重み更新コードを走らせる。to be used for 到着時刻基準の LTD＋trace 更新。
- あわせて、到着時刻を保持する spike-time 量 `st_pre_axon` を GeNN 管理で提供する。

## 確定事項（decision log）

1. **機構は「到着イベント」方式（厳密）** — 毎ステップ全シナプス走査(syn_dynamics ポーリング)
   ではなく、到着した分だけ処理。複数 in-flight でも厳密。
2. **データ構造は D-2（spike queue 再利用＋遅延ソート行）** — 新規 per-synapse キューを作らず、
   GeNN 既存のソースニューロン spike queue（過去 maxDelay step の発火ニューロン記録、
   容量 num_neurons/slot で有界）を読む。各 presynaptic 行を遅延でソートし、遅延別オフセット表で
   「遅延=k のシナプス範囲」を引く。
   - メモリ有界（num_neurons×maxDelay＋既存接続サイズ）。オーバーフロー原理的に無し。
   - **新スケジューリング builtin は不要**（spike queue は GeNN が既に populate 済み）。
   - 却下案: D-1(per-slot シナプス index メールボックス, cap オーバーフロー risk),
     密 num_syn×maxDelay リングバッファ(O(N_syn)/step＋大メモリ)。
3. **`st_pre_axon` は GeNN 管理（`st_pre` と同格）** — ユーザが pre_arrival_syn_code 内で
   `st_pre_axon=t` と書く案は、到着と post 発火が同一 step の時に learn-post が見るか否かが
   カーネル順序依存になり Δt=0 が壊れる。よって GeNN が専用 spike-time 配列として管理し、
   更新順序を一意に定義、`prev_st_pre_axon` も持ち、`$(st_pre_axon)` を substitution 露出。
   （現状 custom_Akita.py delay_corrected の「Δt=0 手補正 +1.0」を不要化する）
4. **`pre_arrival_syn_code`（新 WU コード列）** — 到着 step に per-synapse 実行。用途は LTD＋trace。
   参照可能: `st_post`(per-neuron), per-synapse WU 変数, `t`(=到着時刻)。この範囲で足りる
   (ユーザ確認済み)。`st_pre` はその瞬間 emission+axonal 値なので到着時刻には `t` を使う。
5. **遅延は静的（build/init 時確定）** — D-2 は行を遅延ソートするため、`d` はシミュレーション中に
   変化しない前提。（現状 custom_Akita の d は uint8 WU 変数で不変なので整合）
6. **到着カーネルの挿入位置 = Postsynaptic(learn-post) の直前**。毎 step の順序:
   `neuronUpdate → DenDelayUpdate → SynapseDynamics → Presynaptic → 【updateSynapseArrival】→ Postsynaptic`
   （起動シーケンス: backendCUDAHIP.cc:555-588）。これにより同一 step の pre 到着↔post 発火で:
   到着カーネル(LTD側)は `st_post`(neuronUpdate 済)を、learn-post(LTP側)は直前に書かれた
   `st_pre_axon` を見る → **両側が Δt=0 を観測**。
7. **Δt=0 のタイブレークはモデルの不等号に委ねる**（GeNN はハードコードせず順序保証のみ）。
   現状 akita の「LTD が `dt>0`・LTP が `dt>=0` ＝ Δt=0 は LTP のみ」を踏襲。
   → **custom_Akita.py delay_corrected の Δt=0 手補正(+1.0)が不要化**（本機構の主目的の一つ）。

### D-2 副産物の簡略化
- **新リングポインタ不要**: spike queue を offset k で読むだけ。ptr 回転は neuronUpdate が担当。
- **スケジューリング builtin 不要**: spike queue は GeNN が既に populate 済み。
- **電流と重み更新の到着 step が一致**: denDelay 電流 te+d、到着カーネル spike queue offset k=d → te+d。

8. **宣言要否の原則**: GeNN 自身がその変数の「値」を使って自前処理（ソート/スケジュール/インデックス）
   する場合のみ宣言が要る。→ **`d`(遅延)のみ要宣言**。`w`(重み)・trace 等は GeNN が値を解釈せず
   ユーザコードが渡す/使うだけの「ただのデータ」なので宣言不要。`st_pre_axon` は GeNN が書くので所有。
9. **未決B 確定：遅延ソートは「実体不動＋置換配列」方式**。行の ind/w/d/… は動かさず、
   `_arr_perm[numPre*rowStride]`(各行を遅延昇順に並べた列位置リスト)＋
   `_arr_offset[numPre*(maxDelay+1)]`(neuron n の遅延=k の範囲開始)を追加。既存 `remap`
   (runtime.cc:388-391, 列アクセス用の置換配列)と同型。init の接続確定後フェーズで構築。
   遅延値は **`SET_ARRIVAL_DELAY_VAR("d")`(B1)** で指定した WU 変数から得る
   (pygenn は `create_weight_update_model(..., arrival_delay_var="d")`)。
10. **未決C 確定：GPU 並列は C-a(初版)**。presynaptic(PreSpan)流用＋外側に k=1..maxDelay ループ。
   実装最短・カーネル起動少で **小規模(akita 100n)では最速**(WSL2 起動 floor を増やさない)。
   C-b(prefix-sum でフラット化ワークリスト→均等割当)は負荷分散が良く**大規模/バーストで有利**だが
   準備パス追加で小規模では損 → 大規模化して必要になったら移行。CPU backend は自明(並列不要)。

11. **未決D 確定：st_pre_axon の格納**。使い勝手は st_pre と同一だが**格納は per-synapse 必須**
   （到着時刻がシナプス毎に違うため）。
   - GeNN 所有の per-synapse 内部配列 `_arr_st[numPre*rowStride]`(時刻型=double, batch 対応, id_syn index)。
     到着機構が有効なとき **GeNN が自動生成**（ユーザ SET_VARS 宣言ではない）。
   - `$(st_pre_axon)` を substitution 露出。中身は `_arr_st[id_syn]` を直接読むだけ（軸索補正不要）。
   - 更新は到着カーネル内(learn-post 前): `prev = cur; cur = t;`
   - `prev_st_pre_axon` は**参照時のみ確保**の任意提供（custom_Akita は trace 型で初版不要）。
   - init/reset は負センチネル(`-TIME_MAX`)。メモリ主コストは numSyn×8byte(+prev)。

12. **未決E 確定：reset / merged / batch / fused**。
   - **reset（D-2 特有の要件）**: D-2 は生のスパイクキューを読むため、reset で
     **ソーススパイクキューを 0 クリア（srcSpkCnt=0, spkQuePtr=0）**しないと前トライアル末尾の
     スパイクが新トライアル最初の maxDelay step で偽到着を生む。加えて `_arr_st`/prev を負センチネルへ。
     → **GeNN 側の reset API として用意**（SNN_sim 直接ゼロ埋めでなく）。
   - **merged group**: 新 `SynapseArrivalGroupMerged` を `SynapseDynamicsGroupMerged` と同型に。
     `_arr_perm`/`_arr_offset`/`_arr_st` は merged struct フィールド。
   - **batching**: `_arr_st` は per-batch（numPre*rowStride*batchSize）。`_arr_perm`/`_arr_offset` は
     接続構造＝batch 共通で非 batch。
   - **fused pre**: presynaptic update と同じ fused spike 配列（getFusedSpike）を使う。

## アーキテクチャ（新規ピース）

| # | 部品 | 役割 | 実装の土台（source anchor）|
|---|---|---|---|
| P1 | 新コード列 `pre_arrival_syn_code` | 到着 step に per-synapse 実行 | `weightUpdateModels.h`(SET_*_CODE, getters), `weightUpdateModels.cc`(tokenize/hash), `synapseUpdateGroupMerged.cc`(applySynapseSubstitutions) |
| P2 | 遅延ソート接続＋遅延別オフセット表 | 「遅延=k のシナプス範囲」を引く | sparse connectivity(row_length/ind), init 時に構築 |
| P3 | 到着カーネル `updateSynapseArrival` | 毎 step、過去 slot×遅延から到着分のみ処理 | presynaptic update のスパイク走査(`PostSpan::genUpdate`, presynapticUpdateStrategySIMT.cc:225-) と slot 計算(`preDelaySlot`, backendBase.cc:304-316)を一般化 |
| P4 | `st_pre_axon` / `prev_st_pre_axon` 管理 | 到着時に GeNN が更新、substitution 露出 | `st_pre` 実装(synapseUpdateGroupMerged.cc:115-131)を per-synapse 化。per-synapse 格納 |

- 電流配送は既存 dendritic delay(`addToPostDelay`/`_den_delay`)そのまま流用。
- spike queue 深さは `checkNumDelaySlots(maxDelay)` で確保（dendritic delay と同じ, synapseGroup.cc:552）。

## 到着カーネルの動作（D-2, delay-major）

各 step `t`、遅延 `k = 1..maxDelay` について:
1. spike queue の slot「`t-k`（＝k step 前）」を読む（`preDelaySlot` を k で計算）。
2. そのスロットの発火ニューロン各々について、遅延ソート済み行の**遅延=k の連続範囲**を
   オフセット表で引き、その範囲のシナプスに `pre_arrival_syn_code` を実行、`st_pre_axon=t` を書く。
- 走査量 = Σ_k (k step 前の発火数 × 遅延k の fanout) = 今 step の実到着数（＋ maxDelay 個の
  slot カウンタ確認）。

## 実装 touch-point（synapse_dynamics を端から端まで trace して検証済み）

`synapse_dynamics_code`（自前カーネル＋merged group を持つ最も近い既存機能）の配管を全 trace。
行番号は fork(/home/tanii/genn) 現状。

### A. コード列 `pre_arrival_syn_code` 配管（案A＝受け皿）
- `include/genn/genn/weightUpdateModels.h`: `SET_PRE_ARRIVAL_SYN_CODE` マクロ(:16 付近)／
  `getPreArrivalSynCode()` getter(:63 付近)／token メンバ `m_PreArrivalSynCodeTokens`(:209)／
  `getPreArrivalSynCodeTokens()`(:188)
- `src/genn/genn/weightUpdateModels.cc`: `scanCode` で tokenize(:168)／`getHashDigest` に
  `updateHash(getPreArrivalSynCode())`(:29)
- `pygenn/src/genn.cc`: トランポリン `PYBIND11_OVERRIDE_NAME("get_pre_arrival_syn_code")`(:211 付近)／
  `WRAP_NS_METHOD("get_pre_arrival_syn_code", ...)`(:943 付近)
- `pygenn/genn_model.py`: `create_weight_update_model` の kwarg `pre_arrival_syn_code`(:1297)／
  `body["get_pre_arrival_syn_code"]=...`(:1540)／docstring

### B. `arrival_delay_var` 指定（B1）
- `weightUpdateModels.h`: `SET_ARRIVAL_DELAY_VAR("d")` マクロ＋`getArrivalDelayVar()` getter(hash 対象)
- `weightUpdateModels.cc`: `getHashDigest` へ追加
- `genn.cc`: `WRAP_NS_METHOD("get_arrival_delay_var", ...)`
- `genn_model.py`: kwarg `arrival_delay_var="d"` ＋ body マッピング

### C. 到着カーネル＋merged group（案B＝引き金）
- `synapseUpdateGroupMerged.h/.cc`: 新 `SynapseArrivalGroupMerged`（`SynapseDynamicsGroupMerged` と
  同型）。`generateSynapseUpdate` で `applySynapseSubstitutions(...getPreArrivalSynCodeTokens()...)`
  (:470 の synapse dynamics パターン)
- `modelSpecMerged.h/.cc`: メンバ `m_MergedSynapseArrivalGroups`＋getter(:60,418)／`createMergedGroups`
  を条件 `!areTokensEmpty(getPreArrivalSynCodeTokens())` で登録(:32-33)／`genMergedSynapseArrivalGroups`
  (:206)／struct gen(:185)／host push(:213)
- `synapseGroup.cc`: 「到着カーネル要」判定(:355 の synapse dynamics 判定に倣う)／hash(:1231)／
  ソース neuron の `checkNumDelaySlots(maxArrivalDelay)`(:552)
- `backendSIMT.h/.cc`: kernel enum `KernelSynapseArrivalUpdate`(:29)／KernelNames
  `"updateSynapseArrivalKernel"`(:40)／`genSynapseArrivalKernel`(:805 の synapse dynamics に倣う。
  中身は **C-a＝外側 k=1..maxDelay ループ＋PreSpan 流のスパイク走査**, presynapticUpdateStrategySIMT.cc:225)／
  `getNumSynapseArrivalThreads`(:812)
- `backendCUDAHIP.cc`: カーネル定義 emit(:504 の postsynaptic に倣う)／**起動を Postsynaptic の
  直前に挿入**(:583 付近, decision 6 の順序)／merged struct 定義・push(:588+)
- `backendSingleThreadedCPU.cc`: CPU 版（直列 k→spike→遅延k範囲。並列不要）

### D. データ構造（P2/P4）
- `runtime.cc`: `_arr_perm`(numPre*rowStride)・`_arr_offset`(numPre*(maxDelay+1))・
  `_arr_st`(numPre*rowStride*batch, 時刻型)(+prev 任意) を確保（:362 の rowLength/ind、:366、
  remap/colLength 確保に倣う）
- init: `_arr_perm`/`_arr_offset` を**接続確定後**に `arrival_delay_var` から構築
  （remap 構築が前例。remap フィールド定義 backendBase.cc:251、sparse init で populate）
- `applySynapseSubstitutions` に `$(st_pre_axon)`（`_arr_st[id_syn]` 直読、軸索補正なし）追加
- merged group struct に `_arr_perm`/`_arr_offset`/`_arr_st` フィールド追加

### E. reset
- `runtime.cc`＋pygenn: **ソーススパイクキュー(srcSpkCnt=0, spkQuePtr=0)クリア API**＋
  `_arr_st`/prev を負センチネルへ。SNN_sim の `simulator.reset()` から呼ぶ。

## 実装進捗

- **[済] 案A：`pre_arrival_syn_code` 配管**（weightUpdateModels.h/.cc, genn.cc, genn_model.py）。
- **[済] B1：`arrival_delay_var` 配管**（weightUpdateModels.h/.cc, genn.cc, genn_model.py。hash 対象）。
- **[済] 案B コード生成レイヤ一式（libgenn.a ＋ CPU backend フル make 通過, 2026-07-06）**：
  - 新 merged group `SynapseArrivalGroupMerged`（synapseUpdateGroupMerged.h/.cc）＋ modelSpecMerged 登録
    （member/getter/createMergedGroups 条件=PreArrivalSynCodeTokens 非空/gen*Structs/HostStructArrayPush/hash×2）。
  - kernel enum `KernelSynapseArrivalUpdate`＋name `updateSynapseArrivalKernel`（backendSIMT.h/.cc）、
    optimiser.cc(kernel list＋groupSizes)。
  - `getNumSynapseArrivalThreads`＝num_pre、`genSynapseArrivalKernel`（C-a：thread/spike, 外側 k=1..maxArrivalDelay,
    spike queue slot t-k を読み、遅延=k 範囲を _arr_offset で引いて _arr_perm→synAddress→pre_arrival_syn_code
    実行後 `_arr_st[id_syn]=t`）。backendBase `buildStandardEnvironment(SynapseArrivalGroupMerged)` で
    標準 synapse 環境＋新フィールド `_arr_offset`/`_arr_perm`/`_arr_st`/`_max_arrival_delay`(=maxDendriticDelayTimesteps)。
  - `$(st_pre_axon)` を applySynapseSubstitutions に遅延（lazy）追加（arrival tokens 非空時のみ, `_arr_st` 直読, 軸索補正なし）。
  - backendCUDAHIP：kernel emit＋launch を **Presynaptic と Postsynaptic の間**（decision 6）＋struct/push/const-mem。
  - backendSingleThreadedCPU：直列 arrival ループ（presynaptic と postsynaptic の間）＋struct/push。
  - synapseGroup.cc finalise：arrival 使用時に source neuron へ `checkNumDelaySlots(maxDendriticDelayTimesteps)`＋
    maxDendriticDelayTimesteps 未設定なら例外。
  - runtime.cc：SPARSE ＋ arrival tokens 非空時に `arrOffset`(numPre*(maxD+1))/`arrPerm`(numPre*rowStride)/
    `arrST`(numPre*rowStride*batch, 時刻型) を HOST_DEVICE 確保。

- **[済] 案B ランタイム構築（host-init 接続前提, 2026-07-06）**：`Runtime::buildArrivalStructures()` を
  `initializeSparse()` 末尾で呼ぶ。各 arrival 群につき host の rowLength/ind/`d`(arrival_delay_var) を読み、
  counting sort で各 pre 行を `d` 昇順に並べ `arrPerm`(列内indexの並べ替え)＋`arrOffset[j]=count(d<j)` を構築、
  `arrST` を負センチネル(float/double lowest)初期化し device へ push。`d` は **0-based**（arrival=te+d, decision 48
  と整合）。カーネルは `k=0..maxD-1`, slot t-k, 範囲 `[arrOffset[base+k], arrOffset[base+k+1])`。
  - **制約**: device-init 接続（初期化カーネルで接続生成）には未対応（host に ind/d が無いため）。SNN_sim は
    `set_sparse_connections`＝host-init なので OK。device-init 対応は将来必要になれば pull 後に構築。
  - libgenn.a ＋ CPU backend フル make 通過。
- **[済] reset API（decision E, 2026-07-06）**：`Runtime::resetArrivalState()`（pygenn:
  `runtime.reset_arrival_state()` / `GeNNModel.reset_arrival_state()`）。arrival 群ごとに fused source
  `SpkCnt` を 0 クリア（前トライアル末尾スパイクの偽到着防止）＋ `arrST` を負センチネルへ戻して device へ push。
  spkQuePtr は relative offset のみ効くため未リセットで可（全 slot の cnt=0 で偽到着は起きない）。
  **SNN_sim 側 TODO**: `simulator.reset()` から `self.model.reset_arrival_state()` を呼ぶ。libgenn.a フル make 通過。
- **[済] st_pre_axon の learn-post 側露出（2026-07-06）**：`_arr_st` フィールドを共有
  `buildStandardSynapseEnvironment`（Pre/Post/Dynamics 共通）に arrival tokens 非空ガードで移動。
  → postsynaptic(learn-post) merged group でも `$(st_pre_axon)` が解決可能に（`id_syn` は remap の
  synAddress として学習カーネル内で利用可能, arrival カーネルの id_syn と同じ per-synapse arrST を index）。
  arrival overload からは重複削除。akita の `post_spike_syn_code`（`dt = t - st_pre`）を
  `st_pre_axon` に置換すれば per-synapse 遅延で正しい Δt になる。libgenn.a＋CPU backend フル make 通過。
- **[済] CPU 実機テスト（2026-07-06）**：pygenn 再ビルド（CPU-only）＋小モデルで到着機構を初検証。
  end-to-end で判明・修正した配線バグ:
  1. runtime.cc: allocate の merged group push ループに arrival 群を追加（未追加だと struct 未populate→segfault）。
  2. generateRunner.cc: arrival 群の `m.generateRunner`（EXPORT_FUNC push 宣言, dlsym 可視化）＋timer。
     未追加だと `Cannot find symbol pushMergedSynapseArrivalGroup0ToDevice`。
  3. synapseGroup.cc finalise: source neuron に `setSpikeQueueRequired()`（spike を per-slot 記録）。
  4. neuronGroup.cc: source の fused-spike 集合に arrival 群を含める（`isPreArrivalRequired()` 新設）。
     未追加だと srcSpk 未確保→`unordered_map::at`。
  5. pygenn docStrings.h: 新メソッド2つの doc 定数（WRAP_NS_METHOD の DOC() 用）。
  - **検証結果（decisive）**: 遅延 d=0..3 で「重み更新の到着step」＝「dendritic delay 電流の到着step」が
    完全一致（te+d+1, GeNN の最小1step規約）。**decision 48（電流と重み更新の到着step一致）を実機で確認**。
    テスト: scratchpad/test_arrival.py（到着dispatch）, test_arrival2.py（電流一致）。
  - 注: GeNN 規約により最小1step（axonalDelaySteps=0 でも +1）。d=0→te+1。電流も同じなので整合。
- **[済] reset / st_pre_axon の CPU 実機確認（2026-07-07）**（tests/per_synapse_arrival/）:
  - `test_reset.py`: step0 発火→未到着のうちに `reset_arrival_state()`→以降 t_arr 全て -1（偽到着なし）。**PASS**。
  - `test_stpreaxon.py`: learn-post 内で `$(st_pre_axon)` が per-synapse 到着時刻(=t_arr=[1,2,3,4])と一致。**PASS**。
    （注: learn-post の `t` は GeNN 規約で post 発火の +1 step。`dt = t - st_pre_axon` の絶対値はその分ずれるが、
    st_pre_axon 自体は正しい到着時刻。st_pre も同じ規約なので相対タイミングは正しい。）
  - 4テスト（arrival dispatch / 電流一致 / reset / st_pre_axon）すべて PASS。CPU backend で機構完成。
- **[済] SNN_sim 統合 ＋ CPU 実機検証（2026-07-07, SNN_sim 側は未コミット＝作業ツリー保持）**：
  - `simulator.reset()` に `self.model.reset_arrival_state()` 追加。
  - `custom_Akita.py`: `_trace_dc_syn`/`_nearest_dc_syn`（delay_corrected/nearest の非軸索）を
    **毎ステップ syn_dynamics ポーリング → event-driven `pre_arrival_syn_code` に置換**。
    trace は decay-on-read（前回到着 st_pre_axon から今回まで減衰 +1.0）、LTP は post 発火時に
    st_pre_axon まで減衰して適用。`+1.0 手補正` 削除。snippet に `pre_arrival_syn_code`＋
    `arrival_delay_var="d"` を配線。legacy/axonal パスは不変。
  - **検証: test/core/STDPtest/test_multi_spike.py で E-STDP/I-STDP 各5シナリオ 全PASS**
    （dw を到着時刻ベース全ペア和リファレンスと突合, 誤差~1e-17）。
    特に **Scenario E: Δt=0（到着と post 発火が同時）PASS** = decision 3「+1.0 手補正不要化」実機成立。
- **[済] GPU（CUDA backend）ビルド ＋ 検証（2026-07-07, CUDA 13.2）**：
  `CUDA_PATH=/usr/local/cuda pip install -e .` でビルド。実行時 `LD_LIBRARY_PATH=/usr/lib/wsl/lib`
  （[[cuda_backend_wsl_fix]]）。
  - **GPU 固有バグ修正**: `NeuronGroup::isTrueSpikeRequired()` が `isPreSpikeRequired` のみ判定し
    arrival-only ソースが真スパイクを出さず、GPU 到着カーネルが空キューを読んで到着ゼロ
    （CPU は別経路で記録され偶然動作）。`isPreArrivalRequired()` を追加して修正（commit 2d569cdc0）。
  - **検証: tests/per_synapse_arrival 4テスト＋test_multi_spike.py の akita E/I-STDP 10シナリオ,
    GPU でも全PASS**（dw 誤差~1e-17, Δt=0 含む）。**CPU/GPU 両バックエンドで機構・数式・統合を確認**。
- **[未（任意）] akita 本実験（長時間 SOC スイープ）での挙動確認** — 機構は検証済み。旧 delay_corrected
  との数値一致は test_multi_spike で担保済みだが、長時間 SOC ダイナミクスの再現は本番実験で確認推奨。

### ビルド確認済みコマンド（CPU codegen チェックポイント）
```
cd /home/tanii/genn && make genn -j && make single_threaded_cpu_backend -j   # 両方 PASS
```

### 再ビルド
- C++ 編集後: `pip install -e /home/tanii/genn --no-build-isolation`（CLAUDE.md 参照）。
  Python プロセス再起動要。CUDA は `CUDA_PATH` ＋ WSL ドライバ LD パス（[[cuda_backend_wsl_fix]]）。

## 改善余地・既知の制約（実測にもとづく, 2026-07-07）

実測(SNN_sim/docs/gpu_vs_cpu.md「実装後の実測」)で判明した性能特性と改善余地。数値は 100n/9.9k syn,
400n/160k syn, RTX 5070 Ti/WSL2/CUDA13.2, bench_akita develop レート。

- **実測サマリ**: 新 dc(event-driven) は CPU 100n=11.4µs/step(旧 syn_dynamics 48.6 の ~4.3×高速, axonal 10.9 並)。
  **GPU 100n=40.8µs/step で旧 dc(33.5)より悪化**。GPU はスケール平坦(100n 40.8→400n 46.5µs, syn 16×で1.14×)。CPU は準線形(11.4→44.4)。crossover ~400n。

1. **GPU 小規模の占有率不足（C-a の本質的限界, 最大の改善余地）**：到着カーネルの並列度は
   `getNumSynapseArrivalThreads = num_pre`（発火ソースニューロン数）どまり。100n=100スレッド=数warp で
   GPU 占有率が低く、旧 syn_dynamics(num_pre×rowStride=9,900スレッド, 全シナプス並列)に負ける。
   - **対策A（小改修）**: threads-per-spike 導入。PreSpan の `getNumThreadsPerSpike` と同様、1スパイクの
     fanout(=遅延k範囲の走査)を複数スレッドで分割。`getNumSynapseArrivalThreads` を num_pre×T にし、
     カーネル内で `thread = id % T` を fanout ループの stride に使う。並列度 T倍で GPU 占有率改善。
   - **対策B（設計済みの本命 = 未決C の C-b）**: 発火×遅延の到着シナプスを prefix-sum でフラットな
     ワークリスト化→スレッドへ均等割当。シナプス粒度の並列度で GPU が平坦・高占有に。準備パス(scan)の
     追加launchぶん小規模では損だが、大規模/GPUで最有利。設計 decision 10 で既に想定。
2. **毎 k のループと冗長global read**：各スレッドが k=0..maxD-1 を走査し毎回 `srcSpkCnt[slot]` を読む。
   maxD が大きいと無駄。slot カウンタのシェアド化・早期 break・warp 単位のスパイク先読みで軽減可（効果は限定的）。
3. **WSL2 の per-step 起動 floor（原理的制約）**：100n では GPU の per-step 起動 floor(~20µs+)が支配的で、
   到着カーネルを完全最適化しても axonal+GPU(22.9µs)未満にはならず、CPU(11.4µs)には勝てない。
   → **小規模では GPU 側最適化の投資対効果が原理的に低い**（ネイティブLinuxなら floor が下がり状況改善）。
4. **電流と重み更新の二重スキャン（大改造の余地）**：presynaptic(current=addToPostDelay)と arrival が
   別々にソーススパイクを走査。到着時に電流も配送する統合案（dendritic ring と presynaptic kernel を削減）
   は launch/走査を減らせる可能性があるが、addToPost の到着時投与への作り替えを要する大改造。

**戦略的判断（backend 切替 vs genn 改善）**：
- 現行 akita(100n) は **CPU が既に最善(11.4µs, 72h 8.2h)** で、GPU をどれだけ直しても per-step floor で
  CPU に勝てない → **今は「実験規模で CPU/GPU 切替」が正解**（≤~400n→CPU, 大規模→GPU。crossover ~400n）。
  100n 研究に対して genn 改善(1A/1B)は**無益**（floor 律速）。
- **genn 改善(threads-per-spike / C-b)は「大規模ネットを GPU で回すのがボトルネックになったら」の投資**。
  そのときは 1A(小改修) をまず試し、足りなければ 1B(C-b) へ。小規模研究のためではない。
