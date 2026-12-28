# FigHarvest セッション作業ログ 2026-12-28

公開 FigHarvest VPS (figharvest.starrydata2.org) に対する当日の全作業の記録。コマンド、設定、commit、残課題を網羅。

## 作業全体の達成項目

| 項目 | 説明 |
|---|---|
| Phase 0 | Nginx の Basic 認証を共有 ID (`figharvest`) + 個人別 (`tanaka`, `watanabe`) に分離 |
| Phase 1 | Nginx が認証済みユーザー名を `X-Remote-User` ヘッダで Streamlit に送出 |
| Phase 2 | FigHarvest 側で `X-Remote-User` を優先し、サイドバーの slug 自己申告を readonly 化（なりすまし不可） |
| Phase 3a | `📜 My History` 専用ページを新設（フィルタ / ページング / CSV・Parquet DL） |
| Phase 3b | My History の行クリックで KMDS JSON + figure 画像の drill-down と個別 DL |
| ログアウト UI | サイドバーと My History に 🚪 ログアウトボタン + `/logout` 案内 HTML |
| 英語化 | UI 文字列を全体的に英語化（コメント・docstring・docs は日本語維持） |
| MinerU VPS 展開 | `src/mineru_runner/.venv` 作成 + PP-DocLayoutV2 weights DL |
| wpd-auto backend 設置 | `starrydata/wpd-auto-figharvest` を VPS に展開、ユーザー systemd で稼働 |
| Nginx /wpd-auto/ 統合 | 既存 figharvest server ブロックに snippet で mount、同一 HTTPS オリジンで提供 |
| FigHarvest Sakura モード | 既定を VPS 自前の wpd-auto (loopback API + 相対 iframe) に変更 |

## 本日の commit 一覧（Mac → GitHub fork）

いずれも `feature/v0.9-flet-upgrade` ブランチ、`atsumitanaka/FigHarvest` に push。

| commit | 内容 |
|---|---|
| `469aaff` | Phase 2: Nginx `X-Remote-User` を読み、サイドバーを readonly 化 |
| `e1c9833` | Phase 3a: My History ページ新設 + nav 登録 |
| `ba001b0` | ログアウトボタン (main サイドバー + My History) |
| `ce1208f` | `/logout` 案内 HTML (`config/logout.html`) を repo に追加 |
| `16d8ee0` | Phase 3b: KMDS JSON + figure 画像の drill-down タブ |
| `b280d13` | UI 文字列の英語化 |
| `3727aa6` | wpd-auto backend に Sakura VPS モード追加（既定） |

関連ドキュメント（commit 前に作成済・または今回更新）:

- `REPOSITORY_WORKFLOW_JA.md` (本家 ↔ fork 同期手順)
- `SERVER_OPERATIONS_JA.md` §14 (ttyd 管理用 Web ターミナル)
- `SERVER_OPERATIONS_JA.md` §16 (新規: wpd-auto 設置手順、本ドキュメント追加分)

## 最終的な VPS 状態

### 稼働サービス

| サービス | 管理 | ポート (loopback) | 役割 |
|---|---|---|---|
| `nginx.service` | system | 80 (→301), 443 | TLS 終端 + Basic 認証 + IP 制限 + 各 location のルーティング |
| `figharvest.service` | system | 127.0.0.1:8502 | FigHarvest Streamlit |
| `streamlit.service` | system | 127.0.0.1:8501 | Starrydata Explorer (既存、本日未変更) |
| `wpd-auto-backend.service` | **ユーザー (ubuntu)** | 127.0.0.1:7870 | wpd-auto FastAPI backend (uvicorn) |
| `ttyd.service` | （ユーザー設定済、未検証） | 127.0.0.1:7681 | 管理用 Web ターミナル |

### 公開 URL（`https://figharvest.starrydata2.org/`）

| パス | 用途 | 内部プロキシ先 |
|---|---|---|
| `/` | FigHarvest Streamlit UI | `127.0.0.1:8502` |
| `/logout` | ログアウト案内 (静的) | `/var/www/figharvest-logout.html` |
| `/admin-terminal/` | ttyd Web ターミナル（NIMS 限定・別 Basic 認証） | `127.0.0.1:7681` |
| `/wpd-auto/` | wpd-auto フロント (WebPlotDigitizer 4.7) | `/srv/wpd-auto/www/` (static) |
| `/wpd-auto/api/` | wpd-auto backend API | `127.0.0.1:7870/api/` |
| `/wpd-auto/healthz` | wpd-auto backend health | `127.0.0.1:7870/healthz` |
| `/wpd-auto/source/` | AGPL-3.0 第 13 条用 ソース tarball | `/srv/wpd-auto/source/` |

### Nginx 設定ファイル

| パス | 用途 | 今日の変更 |
|---|---|---|
| `/etc/nginx/sites-available/figharvest` | FigHarvest の HTTPS server ブロック | `X-Remote-User` ヘッダ追加、`include snippets/wpd-auto.conf;` 追加 |
| `/etc/nginx/snippets/wpd-auto.conf` | wpd-auto の location 群 | 新規作成（6 行） |
| `/etc/nginx/.htpasswd-figharvest` | Basic 認証ユーザー一覧 | `tanaka`, `watanabe` を追加（`figharvest` は残置） |
| `/etc/nginx/.htpasswd-figharvest.bak.*` | バックアップ | 4 世代存在 |
| `/etc/nginx/.htpasswd-term` | ttyd 用（別ユーザー・別パスワード） | 既存（本日未変更） |

### Basic 認証と IP 制限

- Basic 認証 realm: `"FigHarvest"`
- 現在の ID: `figharvest`（旧共有）、`tanaka`、`watanabe`
- Nginx access log の `$remote_user` に ID が記録される（個人追跡用）
- IP 制限: NIMS 回線 (`144.213.253.16`) のみ `allow`、他は `403 Forbidden`
- 検証済: モバイル回線から 403、NIMS 回線から 401 (認証プロンプト)

### wpd-auto の site.env（VPS: `~/.config/wpd-auto/site.env`）

```
WPD_AUTO_WEB_DIR=/srv/wpd-auto
WPD_AUTO_STAGING_WEB_DIR=/srv/wpd-auto-staging
WPD_AUTO_DATA_DIR=/home/ubuntu/wpd-auto-data
WPD_AUTO_AUTO_HOURS=
WPD_AUTO_AUTO_TIMEZONE=Asia/Tokyo
WPD_AUTO_PYTHON=python3.12
```

### wpd-auto の app-dir 構成

| パス | 内容 |
|---|---|
| `~/wpd-auto-figharvest/` | git clone 済 (`pr/dataset-multi-select` ブランチ、HEAD `8d35c2b`) |
| `~/.local/share/wpd-auto/current/` | 本番 release (symlink) |
| `~/.local/share/wpd-auto/releases/<commit>/` | 本番 release の実体 |
| `~/.local/share/wpd-auto/venvs/<hash>/` | backend venv (torch CPU 込、約 1.1 GB) |
| `/srv/wpd-auto/www/` | フロントエンド静的ファイル |
| `/srv/wpd-auto/source/` | ソース tarball (AGPL 対応) |
| `/home/ubuntu/wpd-auto-data/production/` | 利用者作業の研究データ保存先 |
| `~/.config/systemd/user/wpd-auto-backend.service` | ユーザー systemd ユニット |

### FigHarvest 側の wpd-auto 既定 URL（Sakura モード）

- 既定モード: **"Sakura VPS (local backend + same-origin iframe)"**
- iframe URL: `/wpd-auto/` （相対 → ブラウザは figharvest.starrydata2.org/wpd-auto/ に解決）
- backend API URL: `http://127.0.0.1:7870/` （Streamlit がサーバー内 loopback で直接呼ぶ）

### deploy.sh の修正点（VPS 上の wpd-auto-figharvest/deploy/deploy.sh）

- 551 行目 `die "$data_parent is not on a mounted disk ..."` → `echo "WARN: single-disk sakura VPS, bypassing data mount check" >&2`
- 理由: さくら VPS が `/` 単一パーティションで、DATA_DIR の親が別マウントであるべきという検査を通せないため
- バックアップ: `deploy/deploy.sh.bak`

### ユーザー systemd 動作に必要な環境設定

- `sudo loginctl enable-linger ubuntu` 実施済（ログアウト後もサービス継続）
- `~/.bashrc` に `export XDG_RUNTIME_DIR=/run/user/$(id -u)` 追加（systemctl --user が bus に繋がらない問題の恒久対策）

### MinerU runner（VPS 上の FigHarvest 配下）

| パス | 内容 |
|---|---|
| `~/FigHarvest/src/mineru_runner/.venv/` | Python 3.12 venv、1.6 GB |
| `~/.autolinedigitizer/models/pp_doclayoutv2_weights/` | PP-DocLayoutV2 weights、215 MB |
| インストール済主要パッケージ | torch 2.15.0 (CPU), torchvision 0.29.2, numpy 2.5.5, opencv-python-headless 5.1.0.95, pymupdf 2.2, pymupdf4llm 2.2, huggingface_hub 0.36.2, hf_xet 1.8.0, transformers 4.55.4, tokenizers 0.21.4, onnxruntime 1.32.0, pillow 13.0.0, safetensors 0.8.0 |

### My History ページで提供される機能

- ヘッダー: 認証済みユーザー名 / DB パス / DB サイズ / 🚪 ログアウトボタン
- フィルタ: Period (Last 7/30/90 days, All time, Custom) / action / provider / DOI 部分一致
- 一覧: 全期間（50 行/ページ、ページング）
- 詳細 (行クリック): 3 タブ (details / KMDS JSON / figures)
- ダウンロード: フィルタ結果 CSV / 全期間 CSV / 全期間 Parquet

### ログアウト関連

- `/etc/nginx/snippets/wpd-auto.conf` の include は `location /` の前
- `/var/www/figharvest-logout.html` に案内ページ（英語化済）
- サイドバーのログアウトボタンは `_render_user_sidebar()` の `X-Remote-User` 分岐内
- My History のログアウトボタンはヘッダー行

## ディスク容量推移

| 時点 | 空き | 使用率 |
|---|---|---|
| 作業開始時（MinerU エラー発覚時） | 2.5 GB | 87% |
| Phase 掃除後（conda clean + apt clean + journal vacuum + pip cache 削除） | 5.2 GB | 73% |
| MinerU `.venv` + weights 投入後 | 3.1 GB | 84% |
| wpd-auto apt (tesseract + node) 導入後 | 2.8 GB | 86% |
| wpd-auto deploy 失敗時（partial venv 1.4 GB） | 1.2 GB | 94% |
| partial venv 削除後 | 2.3 GB | 88% |
| **wpd-auto 本番 deploy 完了後（現在）** | **1.2 GB** | **94%** |

内訳（主要項目）:

| 用途 | 容量 |
|---|---|
| OS + 既存 Starrydata Explorer 等 | ~14 GB |
| FigHarvest (`~/FigHarvest`) + `src/mineru_runner/.venv` + weights | 約 2.0 GB |
| wpd-auto-figharvest + release + backend venv + frontend node_modules + dist | 約 1.8 GB |
| wpd-auto-data | 0 MB（未使用、使用に伴い増加） |

### 掃除・容量管理の運用

- 週 1 の見回りコマンド:
  ```bash
  df -h /
  du -sh ~/FigHarvest/*.duckdb ~/FigHarvest/session_cache ~/.cache ~/miniforge3/pkgs
  ```
- 残容量 1 GB を切ったら実施する掃除:
  ```bash
  conda clean --all -y
  sudo apt-get clean && sudo apt-get autoremove -y
  sudo journalctl --vacuum-size=100M
  rm -rf ~/.cache/pip
  ```
- これらで足りない場合: さくら VPS プラン増強（20GB → 50GB、月額 +400〜800 円）

## 残課題と任意拡張

### 任意: 自動 extract を使えるようにする

現状は calibrate (軸校正) のみ動作、extract (データ点自動抽出) は 503 (weights 未配置)。

- MarkerNet weights (`~95 MB`、NC ライセンス、owner approval 要) を starryai から取得し `~/models/real-chart-bench/real-b1/weights.pt` に配置
- LineNet / BarNet weights も同様（別途）
- LineFormer は GPU 必須なので VPS では非対応

手動 workflow（iframe で点配置）は weights なしで完結可能。

### 任意: staging 環境

- 現状は production のみ
- staging 環境を追加する場合: `deploy/deploy.sh staging` が `/wpd-auto-staging/` と 127.0.0.1:7871 を立てる
- 追加容量: 約 500 MB
- 本番と staging で `venvs/` は共有されるのでフル重複ではない

### 任意: 本家 (`starrydata/wpd-auto`) との同期

VPS 側のリポジトリは `starrydata/wpd-auto-figharvest`（fork）の `pr/dataset-multi-select` ブランチで固定。本家に追従する場合:

```bash
cd ~/wpd-auto-figharvest
git fetch upstream
git merge upstream/main   # or rebase
deploy/deploy.sh production
```

### 任意: VPS プラン増強

- 現状: 2G プラン（20GB、月約 1800 円）
- 候補: 2G プラン 50GB、または 4G プラン
- 手順: さくら管理画面から「プラン変更」→ VPS 再起動（5〜10 分ダウンタイム）

### 保留: Phase 4 / 5

- Phase 4: My History の ZIP 一括 DL（ログ + KMDS + 図ファイル）
- Phase 5: 日別棒グラフ / OA 比率 / provider 別 token 使用量等の可視化

今日の作業では未実装。優先度は使用状況を見てから判断。

## トラブルシュートで得た知見

### 1. systemd user service が `Failed to connect to bus: No medium found` で動かない

**原因**: SSH 経由のセッションで `XDG_RUNTIME_DIR` が継承されない。

**対処**:
1. `sudo loginctl enable-linger ubuntu`
2. `~/.bashrc` に `export XDG_RUNTIME_DIR=/run/user/$(id -u)` を追加
3. 再接続 or `source ~/.bashrc`

### 2. HEREDOC / 複数行コマンドの paste で行末空白や改行が混入

**症状**: 
- `cat > file << 'EOF'` が終端 `EOF` に先行空白が入って無限に `>` プロンプトのまま
- バックスラッシュ改行コマンドが途中で切れて別コマンド化
- 長い 1 行コマンドがターミナル幅で折り返されて複数行扱いになる
- 絵文字や記号（★）を paste 時に一緒に貼ってしまう

**対処**:
- 複数行はできるだけ 1 行の短い形で貼る
- HEREDOC でなく `echo ... >> file` を分割して使う
- ファイルは git commit → pull で配る方式に切り替える
- `sed -i` の短い命令や ANSI-C quoting (`$'...'`) で特殊文字を byte レベル指定

### 3. deploy.sh が `/` 単一ディスク環境を想定していない

**対処**: 当該の `die` を echo に書き換えるパッチ（1 行 sed）。

### 4. NIMS 回線から TCP 22 (SSH) が遮断されている

**対処**: `/admin-terminal/` (ttyd) を HTTPS 配下に立てて NIMS 回線から使えるようにした（§14）。SSH 自体は NIMS 回線外から利用する運用に切替。

## 復旧・運用のクイックリファレンス

### FigHarvest を再起動したい

```bash
sudo systemctl restart figharvest
sudo systemctl status figharvest | head -5
```

### FigHarvest のコードを更新したい

```bash
cd ~/FigHarvest
git pull --ff-only origin feature/v0.9-flet-upgrade
sudo systemctl restart figharvest
```

### wpd-auto backend を再起動したい

```bash
systemctl --user restart wpd-auto-backend
systemctl --user status wpd-auto-backend | head -5
curl -s http://127.0.0.1:7870/healthz
```

### wpd-auto backend / frontend を更新したい

```bash
cd ~/wpd-auto-figharvest
git pull
cd frontend && ./build.sh && cd ..
deploy/deploy.sh production
```

### Nginx 設定変更後

```bash
sudo nginx -t && sudo systemctl reload nginx
```

### Basic 認証ユーザー追加・削除

```bash
# 追加
sudo htpasswd -B /etc/nginx/.htpasswd-figharvest <ID>
# 削除
sudo htpasswd -D /etc/nginx/.htpasswd-figharvest <ID>
# 一覧
sudo cut -d: -f1 /etc/nginx/.htpasswd-figharvest
```

### 容量不足時の掃除

```bash
df -h /
du -sh ~/.cache ~/miniforge3/pkgs ~/FigHarvest
conda clean --all -y
sudo apt-get clean
sudo journalctl --vacuum-size=100M
rm -rf ~/.cache/pip
```

### My History のログを CLI から見たい

```bash
duckdb ~/FigHarvest/tanaka.duckdb "SELECT ts, action, doi, license_status FROM extraction_log ORDER BY ts DESC LIMIT 20"
```

### サイト到達性確認

```bash
# NIMS 内から
curl -sI https://figharvest.starrydata2.org/ -H "Host: figharvest.starrydata2.org"
# wpd-auto 到達
curl -sk -u <ID> https://figharvest.starrydata2.org/wpd-auto/healthz
```

### Nginx アクセスログで監査

```bash
sudo tail -n 50 /var/log/nginx/access.log
sudo grep ' tanaka ' /var/log/nginx/access.log | tail -20
```

## 参照

- サーバー構築手順: `SERVER_OPERATIONS_JA.md`
- リポジトリ運用: `REPOSITORY_WORKFLOW_JA.md`
- FigHarvest リポジトリ (fork): https://github.com/atsumitanaka/FigHarvest
- wpd-auto-figharvest リポジトリ (fork): https://github.com/starrydata/wpd-auto-figharvest
- 公開サイト: https://figharvest.starrydata2.org/ (NIMS 回線限定)
