# FigHarvest サーバー構築・公開・運用マニュアル

- 構築記録：2026年12月23–24日（JST）
- 対象：Ubuntu 24.04 LTS / x86_64、CPU版のFigHarvest（Streamlit）
- ソース：`feature/v0.9-flet-upgrade`、構築時のコミット `ffaa813`（2026-12-24）
- 本書は作業ログに基づく管理者向け記録。すべての設定を実機で再検査したものではない。
- 公開リポジトリ向けのため、実際の管理者名・SSH接続先・認証ファイルの内容・APIキー・秘密鍵・研究データは記載しない。`<...>` は管理者が自身の環境に合わせて置換する箇所。

## 目次

1. [構築結果と構成](#1-構築結果と構成)
2. [サーバーの準備・SSH](#2-サーバーの準備ssh)
3. [Swapとtmux](#3-swapとtmux)
4. [Python実行環境](#4-python実行環境)
5. [依存ライブラリ](#5-依存ライブラリ)
6. [Gitによる更新](#6-gitによる更新)
7. [Streamlitの起動と接続確認](#7-streamlitの起動と接続確認)
8. [DNS](#8-dns)
9. [Basic認証](#9-basic認証)
10. [NginxとHTTPS](#10-nginxとhttps)
11. [systemdによる自動起動](#11-systemdによる自動起動)
12. [日常運用・トラブル対応](#12-日常運用トラブル対応)
13. [データ・バックアップ](#13-データバックアップ)
14. [NIMS 回線向け管理用 Web ターミナル (ttyd)](#14-nims-回線向け管理用-web-ターミナル-ttyd)
15. [同居 wpd-auto バックエンド (/wpd-auto/)](#15-同居-wpd-auto-バックエンド-wpd-auto)
16. [残課題・確認リスト](#16-残課題確認リスト)

## 1. 構築結果と構成

さくらのVPS上の既存Webアプリ（Starrydata Explorer）を維持しつつ、FigHarvestを別のPython環境・内部ポート・Nginx仮想ホスト・認証・systemdサービスで運用する構成とした。HTTPSでの認証成功、systemdの `enabled` / `active (running)`、内部HTTP 200を確認した。実際の再起動試験、全解析機能のテストは未実施。

```mermaid
flowchart TD
    B[利用者のブラウザ] -->|DNSで名前解決| V[VPS: Nginx 80/443]
    V -->|Explorer用ホスト・認証| E[Explorer: 8501 / venv]
    V -->|FigHarvest用ホスト・認証| F[FigHarvest: 127.0.0.1:8502 / Conda]
    S[systemd] -. 自動起動 .-> F
    S -. 自動起動 .-> E
    F --> D[DuckDB・セッションキャッシュ]
```

| 項目 | 内容 |
|---|---|
| OS | Ubuntu 24.04.4 LTS（構築時） |
| メモリ | 約4GB、Swap 4GB（作業記録） |
| ストレージ | 約19.52GB、構築途中で81.8%使用（空き概算3.6GB） |
| 実行環境 | Miniforge / Conda `figharvest` |
| アプリ | `src/FigHarvest.py` |
| 内部ポート | Explorer 8501、FigHarvest 8502 |
| 外部公開 | Nginx、HTTPS、専用Basic認証 |
| 常時稼働 | `figharvest.service` |

DNSは名前からIPを解決する。Nginxはホスト名から転送先を決定し、TLS終端とBasic認証を行う。StreamlitはPythonのWeb UIを配信する。systemdはバックグラウンド実行と起動時の管理を行う。Condaは依存ライブラリを他サービスから分離する。Gitはコードの履歴を管理し、GitHubはその共有元となる。

## 2. サーバーの準備・SSH

Mac側で実行：

```bash
ssh <管理ユーザー>@<VPSのホスト名またはIP>
# 接続診断
ssh -v -o ConnectTimeout=10 <管理ユーザー>@<VPSのホスト名またはIP>
# 切断
exit
```

SSHは暗号化されたリモート操作。MacとUbuntuのプロンプトを確認し、コマンドの実行先を混同しない。`(base)` はConda管理環境、`(figharvest)` はアプリ専用環境。

今回、組織回線からTCP 22がタイムアウトし、許可された別回線では接続できた。DNS変更やパスワードの誤りではなく、ネットワーク経路側の可能性が高い（原因未特定）。組織のセキュリティ設定を変更せず、必要時は管理者に相談する。パスワード入力時に文字が表示されないのは正常。`sudo -v` で権限認証を確認できる。

Mac側のプロキシ診断（出力に機密情報がある場合は共有しない）：

```bash
scutil --proxy
env | grep -i proxy
```

## 3. Swapとtmux

C++ビルド中のメモリ不足に備え、4GBのSwapを追加した。Swapはディスクを補助メモリとして使うため遅く、物理メモリの増設と同等ではない。

```bash
free -h
swapon --show
sudo grep -v '^#' /etc/fstab
```

既存Swapがある場合は再作成しない。新規構築で必要な場合のみ、容量を確認し、管理者の判断でSwapファイルを作成して `mkswap` / `swapon` を実行し、`/etc/fstab` に永続化する。例：`/swapfile none swap sw 0 0`（実際の永続化設定は実機で確認する）。

長時間のビルドにはtmuxを使用した。SSH切断後もビルドが継続し、翌日にMMCVの成功を確認できた。

```bash
tmux new -s figharvest
tmux ls
tmux attach -t figharvest
```

- 一時退出：Ctrl+B、続けてD
- 実行中の処理停止：Ctrl+C
- `top` / `free -h` でCPU・メモリの状況を確認。`cc1plus` が動作していればビルド中の可能性が高い。
- 現在の常時運用はsystemdで行うためtmuxは不要。

## 4. Python実行環境

既存サービスやUbuntu標準Pythonを変更しないようにMiniforgeを導入した。base環境はPython 3.14、FigHarvest専用環境はPython 3.8.20。旧MMCVとの互換性を優先した構築時の構成であり、長期的にはEOLのPython 3.8からの移行が必要。

新規環境を作る場合の参考（既存環境では再実行不要）。Miniforgeの公式リリースから対応インストーラーを取得して内容・配布元を確認する。

```bash
# 取得済みの公式Linux x86_64インストーラーを使う
bash Miniforge3-Linux-x86_64.sh -b -p "$HOME/miniforge3"
"$HOME/miniforge3/bin/conda" init bash
source ~/.bashrc
conda create -n figharvest python=3.8 -y
conda activate figharvest
python --version
which python
conda env list
```

ライブラリ導入には `python -m pip` を使う。`conda deactivate` で抜ける。systemdでは専用環境のPythonを絶対パスで指定するので `conda activate` は不要。

## 5. 依存ライブラリ

### 5.1 構築時の主なバージョン

| ライブラリ | バージョン |
|---|---|
| Python | 3.8.20 |
| torch / torchvision | 2.4.1+cpu / 0.19.1+cpu |
| mmcv-full | 1.7.2 |
| NumPy | 1.24.4（制約） |
| OpenCV | 5.1.0（pip: 5.1.0.95） |
| Streamlit | 1.40.1 |
| DuckDB | 1.3.2 |
| pandas | 2.0.3 |
| PyMuPDF | 1.24.11 |
| scipy / scikit-image | 1.10.1 / 0.21.0 |
| EasyOCR / doclayout_yolo | 1.7.2 / 0.0.4 |
| transformers / huggingface_hub | 4.46.3 / 0.36.2 |
| plotly / matplotlib / pint | 7.1.0 / 3.7.5 / 0.21.1 |
| packaging / pycocotools | 24.2 / 2.0.7 |

完全な環境は `pip freeze` および `conda env export` で記録する。バージョンは作業ログ時点であり、現在の最新版を意味しない。

### 5.2 ビルドとインストール（再構築時の参考）

```bash
sudo apt update
sudo apt install -y build-essential python3-dev
conda activate figharvest
python -m pip install 'setuptools<81' wheel packaging ninja
python -m pip install torch==2.4.1 torchvision==0.19.1 \
  --index-url https://download.pytorch.org/whl/cpu
MMCV_WITH_OPS=1 MAX_JOBS=2 python -m pip install mmcv-full==1.7.2 \
  --no-build-isolation 2>&1 | tee "$HOME/mmcv_build.log"
```

ビルドツール・setuptoolsの実際のバージョンは未確認。`MMCV_WITH_OPS=1` はC++拡張を含むビルド、`MAX_JOBS=2` は並列数の制限、`--no-build-isolation` は現在のPython環境のビルド依存を使う指定。CPU版なのでCUDAは導入していない。

`libGL.so.1` が不足し、OpenCV / MMCVのimportに失敗したため以下で解決：

```bash
sudo apt install -y libgl1 libglib2.0-0t64
```

`pkg_resources` がないエラーは誤ってPython 3.14のbase環境にインストールしたときに発生。既に構築した `figharvest` 環境を使用する。MMCVの再ビルドは不要だった。

`~/figharvest_constraints.txt`（バージョン固定用）の内容：

```text
torch==2.4.1+cpu
torchvision==0.19.1+cpu
mmcv-full==1.7.2
numpy==1.24.4
opencv-python==5.1.0.95
```

```bash
cd ~/FigHarvest
conda activate figharvest
python -m pip freeze > ~/figharvest_before_install.txt
python -m pip install --dry-run -r requirements.txt -c ~/figharvest_constraints.txt
python -m pip install -r requirements.txt -c ~/figharvest_constraints.txt \
  2>&1 | tee ~/figharvest_install.log
python -m pip check
```

DuckDB 1.3.2はソースビルドが長時間続いたが完了し、`duckdb-1.3.2-cp38-cp38-linux_x86_64.whl` がpipキャッシュ内に作成された。`still running` は失敗ではない。メモリ・CPUを確認して待機する。キャッシュの不用意な削除は避ける。

### 5.3 動作確認

```bash
python -c "import streamlit; print(streamlit.__version__)"
python -c "import torch; print(torch.__version__)"
python -c "import mmcv; print(mmcv.__version__); import mmcv.ops; print('MMCV ops OK')"
python -c "import cv2; print(cv2.__version__)"
python -c "import easyocr, doclayout_yolo; print('OCR / layout OK')"
python -c "import duckdb, fitz, pandas; print(duckdb.__version__, pandas.__version__)"
```

上記のimportと `pip check` は正常。MMCV 2.0移行案内のUserWarningはエラーではない。通常版OpenCVとheadless版が共に導入されているので、将来の更新・削除時に同じ `cv2` 名前空間が競合しうる。実際のモデル推論・データ保存は未確認。

## 6. Gitによる更新

Mac側の `~/Documents/FigHarvest` とUbuntu側の `~/FigHarvest` を区別する。構築時のソース取得元は本リポジトリ、ブランチは `feature/v0.9-flet-upgrade`。旧コミット `613c23c` から `ffaa813` へfast-forwardした。旧画面が表示された原因はMac側の `src/FigHarvest.py`、`src/pages/Scopus_Filter.py` に未コミットの変更があったこと（922行追加・528行削除）。ChartDeteサブモジュールのローカル変更やScopus CSV・メタデータはコミット対象に含めなかった。

Macで更新：

```bash
cd ~/Documents/FigHarvest
git status
git remote -v
git branch --show-current
git diff --stat
git diff -- src/FigHarvest.py src/pages/Scopus_Filter.py
# 差分表示から戻るには q
git add src/FigHarvest.py src/pages/Scopus_Filter.py
git diff --cached --stat
git commit -m 'Update FigHarvest'
git push origin feature/v0.9-flet-upgrade
```

Ubuntuで反映：

```bash
cd ~/FigHarvest
git status
git pull --ff-only origin feature/v0.9-flet-upgrade
git log -1 --format='%h %ci %s'
# requirements.txtの変更があれば依存関係・制約を確認してから再起動
sudo systemctl restart figharvest
sudo systemctl status figharvest --no-pager
```

コード更新だけならDNS・Nginx・証明書・認証の再設定は不要。`--ff-only` は不用意なマージを防ぐ。未コミットの変更があるときは `reset --hard` などを使わず先に確認する。`git add .` は研究データ・APIキーの混入リスクがある。Macには別のwpd-auto用リポジトリもあるので操作対象に注意。

## 7. Streamlitの起動と接続確認

公開前の手動起動コマンド（systemd稼働中は同じポートで重複起動しない）：

```bash
conda activate figharvest
cd ~/FigHarvest
python -m streamlit run src/FigHarvest.py \
  --server.address 127.0.0.1 --server.port 8502 --server.headless true
```

localhostのみで待ち受け、8502を使用。headlessはブラウザ自動起動を無効にする。8501は既存Explorerが使用していたため、FigHarvestを8502とした。既存プロセスは停止しない。

```bash
sudo ss -ltnp 'sport = :8501'
sudo ss -ltnp 'sport = :8502'
ps aux | grep '[s]treamlit'
curl -I http://127.0.0.1:8502
```

Mac側からのSSHトンネルで公開前にブラウザ表示を確認した：

```bash
ssh -N -L 8502:127.0.0.1:8502 <管理ユーザー>@<VPSのホスト名またはIP>
```

`http://localhost:8502` に接続。公開後は通常の利用にSSHトンネルは不要。

## 8. DNS

DNSのAレコードはIPv4アドレスを指定する。さくらのドメインコントロールパネルで「登録済みゾーン」→対象ドメインの右端「ゾーン」→「編集」から追加した。ドメイン名のリンクはWebサイトへ移動するだけで、DNS設定画面ではない。既存レコードを変更せず、FigHarvest用のサブドメインを追加する。同じVPSならExplorerと同じIPでよい。TTLは既定値のまま。

| 項目 | 入力例 |
|---|---|
| エントリー名 | figharvest |
| タイプ | A |
| データ | `<VPSのIPv4>` |
| TTL | 既定値 |

```bash
# Mac
 dig +short <FigHarvestのFQDN>
# Ubuntu
 getent ahostsv4 <FigHarvestのFQDN>
```

期待するIPが返ることを確認。HTTPSやNginxの設定はDNSとは別に必要。

## 9. Basic認証

Explorerと独立した認証ファイルを用意した。Basic認証はサイトへのアクセス制限であり、アプリ内部の利用者別DB権限や認可を保証しない。必ずHTTPSと併用する。

```bash
which htpasswd
# 未導入の場合のみ
sudo apt install -y apache2-utils
# 新規作成時のみ -c を使用（既存ファイルを上書きしないこと）
sudo htpasswd -cB /etc/nginx/.htpasswd-figharvest <ログインID>
sudo chown root:www-data /etc/nginx/.htpasswd-figharvest
sudo chmod 640 /etc/nginx/.htpasswd-figharvest
ls -l /etc/nginx/.htpasswd-figharvest
```

`-B` はbcryptハッシュ、`-c` は新規作成。パスワードは対話入力し、チャットやコマンド履歴・Gitに保存しない。Nginx実行ユーザー・グループは環境に合わせる。

```bash
# 追加・パスワード変更：-c を付けない
sudo htpasswd -B /etc/nginx/.htpasswd-figharvest <ログインID>
# ユーザー名のみ確認
sudo cut -d: -f1 /etc/nginx/.htpasswd-figharvest
# ユーザー削除（対象確認後のみ）
sudo htpasswd -D /etc/nginx/.htpasswd-figharvest <削除対象ID>
```

## 10. NginxとHTTPS

### 10.1 既存設定の確認

```bash
sudo systemctl status nginx --no-pager
ls -l /etc/nginx/sites-enabled/
ls -l /etc/nginx/sites-available/
sudo cat /etc/nginx/sites-available/streamlit
sudo certbot certificates
```

既存Explorerの設定は `streamlit`、FigHarvestは専用 `figharvest` を追加。`sites-available` に作成し `sites-enabled` にシンボリックリンクを置く。既存サービスは変更しない。

### 10.2 証明書取得前の設定

`/etc/nginx/sites-available/figharvest` に次の内容を作成する（FQDNを置換）。HTTPで認証情報を送らないよう、最初は404のみ返す。

```nginx
server {
    listen 80;
    server_name FIG_HARVEST_FQDN;
    location / { return 404; }
}
```

```bash
sudo ln -s /etc/nginx/sites-available/figharvest /etc/nginx/sites-enabled/figharvest
sudo nginx -t && sudo systemctl reload nginx
# 実際のドメイン名に置き換える
sudo certbot --nginx -d <FigHarvestのFQDN>
```

`nginx -t` で構文確認が成功した場合のみreloadする。CertbotはLet's Encryptから証明書を取得して配置する。構築時は発行と自動更新設定に成功。有効期限は2027年3月24日と表示された（更新後は変わる）。秘密鍵の内容は共有しない。

### 10.3 最終Nginx設定テンプレート

Certbot成功後、設定をバックアップして最終構成にする。`FIG_HARVEST_FQDN` は実際のFQDNに置き換える。証明書パスは `certbot certificates` の出力に合わせる。

```bash
sudo cp /etc/nginx/sites-available/figharvest /etc/nginx/sites-available/figharvest.bak
```

```nginx
server {
    listen 443 ssl;
    server_name FIG_HARVEST_FQDN;

    ssl_certificate /etc/letsencrypt/live/FIG_HARVEST_FQDN/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/FIG_HARVEST_FQDN/privkey.pem;
    include /etc/letsencrypt/options-ssl-nginx.conf;
    ssl_dhparam /etc/letsencrypt/ssl-dhparams.pem;

    auth_basic "FigHarvest";
    auth_basic_user_file /etc/nginx/.htpasswd-figharvest;
    client_max_body_size 200M;

    location / {
        proxy_pass http://127.0.0.1:8502;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 86400;
        proxy_buffering off;
    }
}
server {
    listen 80;
    server_name FIG_HARVEST_FQDN;
    return 301 https://$host$request_uri;
}
```

| 設定 | 意味 |
|---|---|
| `listen 443 ssl` | HTTPS受付 |
| `server_name` | ドメイン別の振り分け |
| `ssl_certificate` / `ssl_certificate_key` | TLS証明書・秘密鍵パス |
| `auth_basic` / `auth_basic_user_file` | パスワード認証・ハッシュファイル |
| `client_max_body_size 200M` | リクエスト上限（Streamlitの上限も別途確認） |
| `proxy_pass` | localhostのStreamlitに転送 |
| `proxy_http_version` / `Upgrade` / `Connection` | StreamlitのWebSocket通信 |
| `Host` / `X-Real-IP` / `X-Forwarded-*` | 元の接続情報をバックエンドに伝える |
| `proxy_read_timeout 86400` | 読み取り間隔のタイムアウトを24時間に設定 |
| `proxy_buffering off` | 応答のバッファリングを無効化 |
| `return 301` | HTTPをHTTPSへリダイレクト |

```bash
sudo nginx -t && sudo systemctl reload nginx
curl -I https://<FigHarvestのFQDN>
```

`HTTP/1.1 401 Unauthorized` と `WWW-Authenticate: Basic realm="FigHarvest"` は未認証アクセスが拒否されている正常な結果。ブラウザから認証して画面表示を確認した。既存Explorerへの設定変更は行っていない。

証明書確認・更新試験：

```bash
sudo certbot certificates
systemctl list-timers --all | grep certbot
sudo certbot renew --dry-run
```

自動更新試験は未実施。証明書と秘密鍵をGitに含めない。

## 11. systemdによる自動起動

`/etc/systemd/system/figharvest.service` を新規作成。以下はテンプレート。`APP_USER` を実際のユーザー名・グループ名に置換し、ホームとPythonへのパスを実機で確認する。

```ini
[Unit]
Description=FigHarvest Streamlit Application
After=network.target

[Service]
Type=simple
User=APP_USER
Group=APP_USER
WorkingDirectory=/home/APP_USER/FigHarvest
Environment="HOME=/home/APP_USER"
Environment="PATH=/home/APP_USER/miniforge3/envs/figharvest/bin:/usr/local/bin:/usr/bin:/bin"
ExecStart=/home/APP_USER/miniforge3/envs/figharvest/bin/python -m streamlit run src/FigHarvest.py --server.address 127.0.0.1 --server.port 8502 --server.headless true
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

`User`/`Group` は一般ユーザーでの実行、`WorkingDirectory` は作業場所、`ExecStart` は起動コマンド、`Environment` は実行時環境、`Restart=on-failure` は異常終了時の再起動、`RestartSec=5` は再試行までの待機、`After` は起動順序（ネットワーク到達性保証ではない）、`WantedBy` は通常のシステム起動時の有効化先。

```bash
sudo systemctl daemon-reload
sudo systemd-analyze verify /etc/systemd/system/figharvest.service
# tmux内の手動起動プロセスだけを Ctrl+C で停止し、8502が空いたことを確認
sudo ss -ltnp 'sport = :8502'
sudo systemctl enable --now figharvest.service
sudo systemctl status figharvest.service --no-pager
curl -I http://127.0.0.1:8502
```

既存Explorerの `streamlit.service` は変更・停止しない。旧手動起動のPIDは固定せず、その時点で確認する。構築時は `enabled`、`active (running)`、HTTP 200を確認。メモリ394.2MB（peak 862.9MB）は起動後の測定例。Ubuntuの実再起動試験は未実施。

## 12. 日常運用・トラブル対応

ブラウザから公開URLに接続するだけ。SSHやtmux、Macの電源を維持する必要なし。以下はUbuntu側管理コマンド。

| 操作 | コマンド |
|---|---|
| 状態確認 | `sudo systemctl status figharvest --no-pager` |
| 再起動 | `sudo systemctl restart figharvest` |
| 停止 | `sudo systemctl stop figharvest` |
| 起動 | `sudo systemctl start figharvest` |
| ログ100行 | `sudo journalctl -u figharvest -n 100 --no-pager` |
| ログ追跡（Ctrl+Cで終了） | `sudo journalctl -u figharvest -f` |
| Nginx構文 | `sudo nginx -t` |
| ディスク | `df -h /` |
| メモリ・Swap | `free -h` |
| バージョン | `git -C ~/FigHarvest log -1 --format='%h %ci %s'` |

| 症状 | 原因・対処 |
|---|---|
| SSHタイムアウト | 認証前の通信問題。組織管理者に相談、許可された回線で診断 |
| `pkg_resources` 不足 | 誤ったbase環境。専用環境を使う |
| `libGL.so.1` 不足 | libgl1等が必要 |
| wheelビルド長時間 | C++コンパイル中。top/freeで確認 |
| 8501競合 | Explorer稼働中。8502を使用 |
| 古い画面 | Mac上の未コミット変更。commit/push/pull/restart |
| DNS編集画面が開かない | ドメイン名リンクでなく「ゾーン」ボタン |
| HTTP 401 | Basic認証未認証（正常な拒否） |
| HTTP 502 | バックエンド停止や転送先異常。systemd、内部HTTP、Nginxを確認 |
| HTTP 413 | Nginx/Streamlitのアップロード上限を確認 |
| TLSエラー | 証明書期限・DNS・自動更新を確認 |
| MMCV移行警告 | 今回は読み込み成功、アップグレード不要 |
| `st.navigation` 警告 | pagesディレクトリ併用についての警告。必要時ログ全行を確認 |

公開URLが開かない場合は、SSH → systemd → localhost:8502 → Nginx構文とログ → DNS/TLS/Basic認証の順に切り分ける。原因が不明なままサーバー全体の再起動や環境の再構築をしない。

## 13. データ・バックアップ

主なコード：`src/FigHarvest.py`（UI）、`src/pages/Scopus_Filter.py`（OA選別）、`src/ald_db.py`（DuckDB）、`src/pdf_figures.py`（図抽出）、`src/chartdete_infer.py`、`src/marker_extractor.py`、`src/kmds_editor.py`、`src/kmds_parallel.py`、`src/vlm_verifier.py`、`src/license_utils.py`、`src/github_sync.py`。詳細はREADME参照。DBにはpapers、samples、measurements、curve_points、extraction_log等がある。

ソースコードはGit、実行時データ（DuckDB、session_cache、アップロードファイル等）は別管理。実際の保存先をコード・設定・画面で確認してから保護する。READMEのローカルPC向けパスをサーバーの実パスと混同しない。稼働中DBの単純コピーは整合性の問題があり、サービス停止中か適切なDBバックアップ手段でコピーする。復元試験も実施する。秘密鍵、認証ハッシュ、APIキー、研究データは公開Gitに保存しない。

```bash
conda activate figharvest
python -m pip freeze > ~/figharvest_installed.txt
conda env export -n figharvest > ~/figharvest_environment.yml
```

環境の記録に加え、MMCV/DuckDBのビルド済みwheel、Ubuntu依存、Gitサブモジュールの変更記録、Nginx・systemd・DNS設定を非公開バックアップに保存する。GitHubのソースだけでは稼働データを復元できない。環境エクスポートに秘密やローカル情報がないか確認する。

## 14. NIMS 回線向け管理用 Web ターミナル (ttyd)

### 15.1 背景と目的

NIMS 組織回線は境界ファイアウォールで TCP 22 (SSH) outbound を遮断しているため、NIMS オフィスからは SSH で VPS に入れない（`§2` の記録通り）。さくらの VNC コンソールは入れるがコピー・ペースト不可、日本語入力不可、履歴スクロール不可で日常運用には使えない。

HTTP/HTTPS (443) は NIMS 回線でも通るため、VPS 上に Web ターミナル `ttyd` を立て、既存 Nginx の下に Basic 認証付きで公開する。これで NIMS オフィスからブラウザだけで `git pull` / `systemctl restart` などの日常操作が可能になる。

設計方針:
- 公開 URL は推測されにくいパス (本書例: `/term-5u6xlasf/`)
- Basic 認証は **FigHarvest 本体とは別の htpasswd ファイル** で分離（閲覧者 ≠ シェル操作可能者）
- ttyd 自身の `--credential` も重ねて二段認証
- ttyd は 127.0.0.1:7681 で bind、systemd で常駐、専用ユーザー権限
- 初回構築のみ非 NIMS 回線 (自宅等) からの SSH が必要。以降は NIMS 回線で完結

### 15.2 前提

- 構築時点では VPS に SSH で入れる環境（自宅回線 or テザリング）
- FigHarvest 用の Nginx 設定 (`/etc/nginx/sites-available/figharvest`) が稼働中
- Let's Encrypt 証明書が有効
- 一般ユーザー (APP_USER) が sudo 可能

### 15.3 ttyd バイナリの導入

apt 版は古いことが多いので、GitHub Releases の公式 static バイナリを使う。

```bash
# 最新 release 確認
curl -s https://api.github.com/repos/tsl0922/ttyd/releases/latest \
    | grep tag_name

# x86_64 用 static バイナリを /usr/local/bin に配置
cd /tmp
curl -LO https://github.com/tsl0922/ttyd/releases/latest/download/ttyd.x86_64
sudo install -m 0755 ttyd.x86_64 /usr/local/bin/ttyd
ttyd --version
```

ARM 版サーバーなら `ttyd.aarch64` を取得する。バイナリの入手元・バージョン・sha256 を記録しておく。

### 15.4 専用 htpasswd の作成

FigHarvest 用とは別のパスワードファイルを作る。最初の 1 ユーザー追加のみ `-c` を付ける。

```bash
# 新規作成（既存ファイルは上書きされるので最初の1回のみ -c を付ける）
sudo htpasswd -B -c /etc/nginx/.htpasswd-term <ログインID>
# 2 人目以降は -c を外す
sudo htpasswd -B /etc/nginx/.htpasswd-term <別のログインID>
sudo chown root:www-data /etc/nginx/.htpasswd-term
sudo chmod 640 /etc/nginx/.htpasswd-term
```

### 15.5 systemd ユニット

`/etc/systemd/system/ttyd.service` を新規作成。`APP_USER` を実ユーザー名に置換、`TTYD_PASS` は十分に長いランダム文字列を設定する。

```ini
[Unit]
Description=ttyd web terminal (admin console)
After=network.target

[Service]
Type=simple
User=APP_USER
Group=APP_USER
WorkingDirectory=/home/APP_USER
Environment="HOME=/home/APP_USER"
Environment="TERM=xterm-256color"
ExecStart=/usr/local/bin/ttyd \
    --interface 127.0.0.1 \
    --port 7681 \
    --credential APP_USER:TTYD_PASS \
    --writable \
    --max-clients 2 \
    --check-origin \
    --base-path /term-5u6xlasf \
    /bin/bash
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

主要オプション:

| オプション | 意味 |
|---|---|
| `--interface 127.0.0.1` | localhost のみ待受。Nginx 経由以外は到達不可 |
| `--port 7681` | 内部ポート。他サービスと重複していないか確認 |
| `--credential user:pass` | ttyd 自身の Basic 認証。Nginx と二段 |
| `--writable` | 入力を許可（これを外すと読み取り専用） |
| `--max-clients 2` | 同時セッション上限。過剰接続の抑止 |
| `--check-origin` | Origin ヘッダ検査で CSRF 対策 |
| `--base-path /term-...` | ttyd 側が認識するベースパス（Nginx の location と一致必須） |
| `/bin/bash` | 起動するシェル |

APP_USER は `sudo` 可能な一般ユーザー。root で ttyd を起動してはならない。

```bash
sudo systemctl daemon-reload
sudo systemd-analyze verify /etc/systemd/system/ttyd.service
sudo ss -ltnp 'sport = :7681'           # 事前に 7681 が空いていることを確認
sudo systemctl enable --now ttyd.service
sudo systemctl status ttyd --no-pager
curl -I http://127.0.0.1:7681/term-5u6xlasf/
```

`401 Unauthorized` が返れば正常（ttyd 側の認証が効いている）。

### 15.6 Nginx に location を追加

`§10.3` の `/etc/nginx/sites-available/figharvest` に `location /term-5u6xlasf/` を追加する。既存の `location /` ブロックは変更しない。

```nginx
    location /term-5u6xlasf/ {
        auth_basic "FigHarvest admin terminal";
        auth_basic_user_file /etc/nginx/.htpasswd-term;

        proxy_pass http://127.0.0.1:7681/term-5u6xlasf/;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 86400;
        proxy_send_timeout 86400;
        proxy_buffering off;
    }
```

ポイント:
- `auth_basic_user_file` は FigHarvest 本体の `/etc/nginx/.htpasswd-figharvest` **ではなく** 別ファイル `.htpasswd-term` を指定
- `proxy_pass` の末尾スラッシュと location のパスを一致させる
- WebSocket (`Upgrade` / `Connection`) を通すことがターミナルの動作に必須
- `proxy_read_timeout 86400` で長時間放置した端末が切れないようにする

```bash
sudo nginx -t && sudo systemctl reload nginx
```

### 15.7 動作確認

ブラウザから `https://<FigHarvestのFQDN>/term-5u6xlasf/` を開く。

1. 最初に Nginx の Basic 認証ダイアログ（`.htpasswd-term` の資格情報）
2. 通過すると ttyd の Basic 認証ダイアログ（`--credential` の資格情報）
3. 通過するとターミナルが表示され、プロンプトが `APP_USER@<hostname>` で出る
4. `whoami` / `pwd` / `ls ~/FigHarvest` で疎通確認
5. ブラウザの Cmd+C / Cmd+V で選択範囲のコピー・ペーストが機能することを確認
6. `exit` でセッション終了 → 自動的に再接続ボタンが出る

### 15.8 日常運用コマンド（NIMS 回線から実行）

ブラウザ内ターミナルで通常の bash が使える。例:

```bash
cd ~/FigHarvest
git status
git pull --ff-only origin feature/v0.9-flet-upgrade
git log -1 --format='%h %ci %s'

sudo systemctl restart figharvest
sudo systemctl status figharvest --no-pager
sudo journalctl -u figharvest -n 50 --no-pager

df -h /
du -sh ~/FigHarvest ~/FigHarvest/*.duckdb ~/FigHarvest/session_cache
```

ttyd 自身の運用:

| 操作 | コマンド |
|---|---|
| 状態確認 | `sudo systemctl status ttyd --no-pager` |
| 再起動 | `sudo systemctl restart ttyd` |
| 停止 | `sudo systemctl stop ttyd` |
| ログ | `sudo journalctl -u ttyd -n 100 --no-pager` |
| アクセスログ | `sudo tail -f /var/log/nginx/access.log` |
| パスワード変更 (Nginx 側) | `sudo htpasswd -B /etc/nginx/.htpasswd-term <ID>` |
| パスワード変更 (ttyd 側) | ユニットの `TTYD_PASS` を書き換え → `daemon-reload` → `restart` |

### 15.9 セキュリティ注意事項

- ttyd を一度でも立てたら、**シェル越しに VPS 上のあらゆる操作が可能**になる。パスワード漏洩は SSH 鍵漏洩と同等のリスクと扱う
- `TTYD_PASS` は十分な長さの乱数（例: `openssl rand -base64 24`）
- `.htpasswd-term` の ID は FigHarvest 本体の `.htpasswd-figharvest` と**別の ID・別のパスワード**にする
- ttyd セッションから `sudo` する際の sudoers 設定は現状のまま。passwordless sudo は設定しない
- 使用後はターミナル上で `exit` を打ち、ブラウザタブも閉じる（セッション放置を避ける）
- Nginx のアクセスログで `/term-5u6xlasf/` へのアクセスを定期確認。身に覚えのない IP があれば即パス変更
- URL パス (`/term-5u6xlasf/`) は秘匿情報ではないが、SNS や公開 Git にベタ書きしない
- 構成変更（パスワードローテ、停止、URL パス変更）は本書のこの節を更新する

### 15.10 不要になったときの撤去

```bash
sudo systemctl disable --now ttyd.service
sudo rm /etc/systemd/system/ttyd.service
sudo systemctl daemon-reload
sudo rm /usr/local/bin/ttyd
sudo rm /etc/nginx/.htpasswd-term
# Nginx の location /term-.../ ブロックを削除
sudo nginx -t && sudo systemctl reload nginx
```

## 15. 同居 wpd-auto バックエンド (/wpd-auto/)

### 15.1 背景

当初 FigHarvest の `wpd-auto` 依存先は NIMS イントラ `http://starryai.nims.go.jp/wpd-auto/` だったが、外部 VPS からは DNS 解決・HTTP 到達不可で auto digitize が失敗する。これを解決するため、本 VPS 上に `wpd-auto` を同居させ、同一オリジン `/wpd-auto/` でホストする。

- iframe (ブラウザ側): `/wpd-auto/` (相対)、既存 Basic 認証と IP 制限を継承
- backend API (Streamlit サーバー側): `http://127.0.0.1:7870/` (loopback 直接)
- 認証なし公開はしない（NIMS IP 制限 + Basic 認証配下）

### 15.2 前提

- wpd-auto-figharvest リポジトリは private (`starrydata/wpd-auto-figharvest`)。GitHub PAT で clone
- Python 3.12、Node.js 18+、Tesseract 5、nginx が既に導入済
- ユーザー systemd (`loginctl enable-linger ubuntu` 済、`XDG_RUNTIME_DIR` 設定済)
- `/` 単一パーティションのため `deploy.sh` の DATA_DIR マウント検査を 1 箇所パッチ

### 15.3 前提パッケージ

```bash
sudo apt install -y tesseract-ocr tesseract-ocr-eng nodejs npm build-essential
tesseract --version | head -1
node --version
```

### 15.4 リポジトリ clone と site.env

```bash
cd ~
git clone https://github.com/starrydata/wpd-auto-figharvest.git
# username: GitHub ユーザー、password: PAT (repo scope、画面に貼らず端末に直接 paste)
cd ~/wpd-auto-figharvest
git checkout pr/dataset-multi-select
```

```bash
mkdir -p ~/.config/wpd-auto
echo 'WPD_AUTO_WEB_DIR=/srv/wpd-auto' > ~/.config/wpd-auto/site.env
echo 'WPD_AUTO_STAGING_WEB_DIR=/srv/wpd-auto-staging' >> ~/.config/wpd-auto/site.env
echo 'WPD_AUTO_DATA_DIR=/home/ubuntu/wpd-auto-data' >> ~/.config/wpd-auto/site.env
echo 'WPD_AUTO_AUTO_HOURS=' >> ~/.config/wpd-auto/site.env
echo 'WPD_AUTO_AUTO_TIMEZONE=Asia/Tokyo' >> ~/.config/wpd-auto/site.env
echo 'WPD_AUTO_PYTHON=python3.12' >> ~/.config/wpd-auto/site.env
chmod 600 ~/.config/wpd-auto/site.env
```

### 15.5 必要ディレクトリ

```bash
sudo install -d -o ubuntu -g ubuntu -m 755 /srv/wpd-auto
sudo install -d -o ubuntu -g ubuntu -m 755 /srv/wpd-auto-staging
mkdir -p /home/ubuntu/wpd-auto-data
```

### 15.6 deploy.sh の DATA_DIR 検査パッチ

さくら VPS は `/` 単一パーティションで、`$WPD_AUTO_DATA_DIR` の親が別マウントであることを deploy.sh が強要すると `die` で停止する。1 箇所を echo に差し替えて無効化する。

```bash
cd ~/wpd-auto-figharvest
cp deploy/deploy.sh deploy/deploy.sh.bak
sudo sed -i $'/die "\\$data_parent is not on a mounted disk/c\\  echo "WARN: single-disk sakura VPS, bypassing data mount check" >&2' deploy/deploy.sh
grep -n "WARN: single-disk\\|is not on a mounted disk" deploy/deploy.sh
```

→ 551 行目付近に新しい `echo "WARN: ..."` が出て、元の `die` 行が消えていること、`warn` のある 531 行目は残っていること（害なし）。

### 15.7 frontend 用の最小 backend venv (jinja2 のみ)

`backend/.venv/bin/python` は `frontend/build.sh` の `renderHTML.py` 実行用。本来 `requirements.txt + requirements-torch.txt` 全部入れる想定だが、本番 venv は別途 deploy.sh が作るので、ここは **jinja2 だけの最小構成**で十分。

```bash
cd ~/wpd-auto-figharvest/backend
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip jinja2
.venv/bin/python -c "import jinja2; print('jinja2', jinja2.__version__)"
```

### 15.8 frontend ビルド

```bash
cd ~/wpd-auto-figharvest
frontend/build.sh
```

→ `npm install` で 270+ パッケージ、ビルド後 `frontend/dist/` が作られる。

### 15.9 ユーザー systemd の bus を使えるようにする

一度でも SSH で `systemctl --user` が `Failed to connect to bus: No medium found` を出した経験があれば、下記で恒久対処。

```bash
sudo loginctl enable-linger ubuntu
sudo loginctl show-user ubuntu --property=State --property=Linger
# → State=active, Linger=yes
```

```bash
# ログイン直後に XDG_RUNTIME_DIR が通るよう .bashrc に追加
echo 'export XDG_RUNTIME_DIR=/run/user/$(id -u)' >> ~/.bashrc
```

一度 SSH を切って再接続し、確認:

```bash
systemctl --user list-units --type=service --no-legend 2>&1 | head -3
# → dbus.service loaded active running D-Bus User Message Bus が出れば OK
```

### 15.10 本番デプロイ

```bash
cd ~/wpd-auto-figharvest
deploy/deploy.sh check   # 設定・解決パスの確認
deploy/deploy.sh production
```

成功すると:

- backend venv: `~/.local/share/wpd-auto/venvs/<hash>/` (torch CPU 込、約 1.1 GB)
- release 配置: `~/.local/share/wpd-auto/releases/<commit>/`
- `~/.local/share/wpd-auto/current` が最新 release への symlink
- `/srv/wpd-auto/www/` にフロントエンド配置
- `/srv/wpd-auto/source/` に AGPL 用 ソース tarball
- ユーザー systemd ユニット: `~/.config/systemd/user/wpd-auto-backend.service`
- `healthz: ok` が終盤に出れば成功

想定される末尾の警告:

- `no LineFormer environment` → LineFormer は GPU 必須、VPS では利用せずスキップで OK
- `nginx not reachable at http://127.0.0.1/wpd-auto/ (SSL CERTIFICATE_VERIFY_FAILED ...)` → 127.0.0.1 直接アクセスで証明書ドメイン不一致、Nginx の `/wpd-auto/` location を追加前なら正常

### 15.11 疎通確認

```bash
systemctl --user status wpd-auto-backend --no-pager | head -10
curl -s http://127.0.0.1:7870/healthz
```

→ `Active: active (running)` と、`{"status":"ok","engine":{"name":"real-chart-bench","version":"v4",...}}` JSON。

### 15.12 Nginx snippet 追加

`/etc/nginx/snippets/wpd-auto.conf` に wpd-auto の location を切り出し、既存 figharvest server ブロックから include する。

```bash
sudo mkdir -p /etc/nginx/snippets
echo '# wpd-auto locations: inherits auth_basic + IP allow/deny + HTTPS from parent' | sudo tee /etc/nginx/snippets/wpd-auto.conf
echo 'location = /wpd-auto { return 301 /wpd-auto/; }' | sudo tee -a /etc/nginx/snippets/wpd-auto.conf
echo 'location /wpd-auto/ { alias /srv/wpd-auto/www/; index index.html; expires -1; }' | sudo tee -a /etc/nginx/snippets/wpd-auto.conf
echo 'location /wpd-auto/source/ { alias /srv/wpd-auto/source/; autoindex on; types { application/gzip gz; } }' | sudo tee -a /etc/nginx/snippets/wpd-auto.conf
echo 'location /wpd-auto/api/ { proxy_pass http://127.0.0.1:7870/api/; proxy_http_version 1.1; proxy_set_header Host $host; proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for; proxy_set_header X-Forwarded-Proto $scheme; proxy_connect_timeout 10s; proxy_send_timeout 180s; proxy_read_timeout 180s; client_max_body_size 10m; }' | sudo tee -a /etc/nginx/snippets/wpd-auto.conf
echo 'location = /wpd-auto/healthz { proxy_pass http://127.0.0.1:7870/healthz; proxy_read_timeout 30s; }' | sudo tee -a /etc/nginx/snippets/wpd-auto.conf
```

```bash
sudo cp /etc/nginx/sites-available/figharvest /etc/nginx/sites-available/figharvest.bak.beforewpda.$(date +%Y%m%d-%H%M%S)
sudo sed -i '/location \\/ {/i\\    include /etc/nginx/snippets/wpd-auto.conf;' /etc/nginx/sites-available/figharvest
sudo nginx -t && sudo systemctl reload nginx
```

### 15.13 ブラウザからの到達確認

NIMS 回線から:

- `https://figharvest.starrydata2.org/wpd-auto/healthz` → JSON
- `https://figharvest.starrydata2.org/wpd-auto/` → WebPlotDigitizer 4.7 UI
- 両方とも FigHarvest 本体と**同じ Basic 認証**でログイン可（同一 realm）

### 15.14 FigHarvest 側の既定モード

`src/FigHarvest.py` の `_render_sidebar` 内、`_WPD_MODES` に "Sakura VPS (local backend + same-origin iframe)" を追加し、`index=0` で既定化する（この commit は `3727aa6`）。これにより:

- iframe URL: `/wpd-auto/` (相対)
- API URL: `http://127.0.0.1:7870/` (サーバー内 loopback)

### 15.15 動作確認 (フル workflow)

ブラウザから `https://figharvest.starrydata2.org/`:

1. Paper → wpd-auto タブで PDF ドロップ
2. 図選択 (MinerU 等)
3. `Auto digitize ... → create in wpd-auto` クリック
4. `wpd-auto running version: 0.3.0 · build N · <commit>` のバナーで同居 backend に接続していることを確認
5. calibrate は成功、extract は weights 未配置なら `HTTP 503`（想定通り）
6. Step 3 の iframe が WebPlotDigitizer UI を表示、手動で軸設定 / 点配置可能

### 15.16 更新・運用コマンド

更新:

```bash
cd ~/wpd-auto-figharvest
git fetch origin
git log --oneline HEAD..origin/pr/dataset-multi-select
git pull --ff-only
cd frontend && ./build.sh && cd ..
deploy/deploy.sh production
```

再起動:

```bash
systemctl --user restart wpd-auto-backend
systemctl --user status wpd-auto-backend --no-pager | head -5
curl -s http://127.0.0.1:7870/healthz
```

ログ:

```bash
journalctl --user -u wpd-auto-backend -n 100 --no-pager
```

### 15.17 残機能・制約

| 機能 | 状態 | 備考 |
|---|---|---|
| Auto axis calibration (rcb-v4) | ✅ 動作 | vendored コード、weights 不要 |
| Auto extract (MarkerNet) | ❌ `weights_missing` 503 | weights 配置で有効化 |
| Auto extract (LineNet) | ❌ | 同上 |
| Auto extract (LineFormer) | ❌ | GPU 必須、VPS 未対応 |
| Auto extract (BarNet) | ❌ | 同 MarkerNet |
| Manual review iframe | ✅ 動作 | 手動 workflow 可 |
| Staging 環境 | ⬜ 未設置 | 必要になったら `deploy/deploy.sh staging` |

### 15.18 撤去手順

```bash
systemctl --user disable --now wpd-auto-backend
rm -rf ~/.config/systemd/user/wpd-auto-backend.service
systemctl --user daemon-reload
sudo rm /etc/nginx/snippets/wpd-auto.conf
sudo sed -i '/include \\/etc\\/nginx\\/snippets\\/wpd-auto.conf;/d' /etc/nginx/sites-available/figharvest
sudo nginx -t && sudo systemctl reload nginx
rm -rf ~/.local/share/wpd-auto
sudo rm -rf /srv/wpd-auto /srv/wpd-auto-staging
```

## 16. 残課題・確認リスト

### 構築時に確認済み

- [x] Swap追加、専用Conda環境、CPU PyTorch、MMCV C++拡張、DuckDBのビルド
- [x] 依存ライブラリの読み込みとpip check
- [x] MacからGitHub経由で最新版をUbuntuに反映
- [x] 手動起動、SSHトンネル経由の画面表示
- [x] DNS反映、専用Basic認証、HTTPS証明書取得、外部URLでのログイン
- [x] systemd enabled / active、内部HTTP 200

### 追加確認事項

- [ ] systemd切替後の外部ブラウザ表示、実際のサーバー再起動後の起動（計画停止時）
- [ ] 組織回線からのHTTPS接続
- [ ] PDFアップロード・図抽出・パネル分割・OCR・グラフ数値化（利用する場合はLineFormer/ChartDete）
- [ ] KMDS抽出・編集・DuckDBへの保存・Data Browser・Scopus Filter・wpd-autoとの連携
- [ ] wpd-autoのバックエンドへのサーバー側到達性、およびブラウザのmixed content等の確認（外部VPSでは組織内サービスに到達できない可能性）
- [ ] 複数ユーザーの権限・データ分離、APIキー・消費費用・PDFの利用許諾、ログと保存方針。Basic認証だけでデータ分離は保証されない。READMEは個人インストール推奨であり、共有運用の安全性は別途検証する
- [ ] ディスク空き容量対策、モデルのダウンロード容量とCPU/RAM使用量の測定
- [ ] certbot更新テスト、バックアップと復元試験
- [ ] Python 3.8のサポート終了への対策（新環境で互換性検証後に移行）
- [ ] OpenCV通常版とheadless版の整合性確認
- [ ] OSのセキュリティ更新、SSH鍵認証、ファイアウォール設定の確認。Explorerの8501は全インターフェース待受だったため外部公開制限を確認する

```bash
df -h /
free -h
du -h --max-depth=1 "$HOME" | sort -h
du -sh ~/.cache ~/miniforge3/pkgs ~/FigHarvest
```

空き容量を調べてからキャッシュやモデルを整理する。ビルド済みwheelやDBを不用意に削除しない。OS更新・サービス再起動は既存Explorerへの影響を考慮して計画的に行う。

---

本書は運用の再現・引き継ぎ用の公開可能なテンプレート。管理者固有の実設定は非公開の完全記録版で管理する。
