# FigHarvest リポジトリ運用マニュアル

- 作成日: 2026-12-25（JST）
- 対象: `figharvest.starrydata2.org` の公開サイトとソースコードの対応関係、更新フロー、本家との同期手順
- 補足: サーバー構築・systemd・Nginx・HTTPS 等の運用詳細は `SERVER_OPERATIONS_JA.md` を参照。本書はリポジトリ側の運用に特化。

## 目次

1. [公開サイトとリポジトリの対応関係](#1-公開サイトとリポジトリの対応関係)
2. [二本立てリポジトリの役割](#2-二本立てリポジトリの役割)
3. [ローカル作業ディレクトリと remote 構成](#3-ローカル作業ディレクトリと-remote-構成)
4. [ブランチ戦略](#4-ブランチ戦略)
5. [更新フロー: Mac → GitHub → VPS](#5-更新フロー-mac--github--vps)
6. [本家 (starrydata/FigHarvest) との同期](#6-本家-starrydatafigharvest-との同期)
7. [コミット対象の注意点](#7-コミット対象の注意点)
8. [トラブル対応](#8-トラブル対応)
9. [参照リンクと関連ファイル](#9-参照リンクと関連ファイル)

## 1. 公開サイトとリポジトリの対応関係

| 項目 | 値 |
|---|---|
| 公開 URL | https://figharvest.starrydata2.org/ |
| サーバー | さくらインターネット VPS (Ubuntu 24.04 LTS) |
| 配信 | Nginx (TLS 終端 + Basic 認証) → Streamlit 127.0.0.1:8502 |
| 常時稼働 | `figharvest.service` (systemd) |
| サーバー内コード | `~/FigHarvest`（Ubuntu 側） |
| デプロイ元 GitHub | https://github.com/atsumitanaka/FigHarvest |
| 本家 GitHub | https://github.com/starrydata/FigHarvest |
| 稼働ブランチ | `feature/v0.9-flet-upgrade` |
| 構築時コミット | `ffaa813`（2026-12-24） |

公開サイトのコードは GitHub の本家ではなく、個人フォーク (`atsumitanaka/FigHarvest`) の `feature/v0.9-flet-upgrade` ブランチが実体。両リポジトリは同一ブランチで同期を保つ運用。

## 2. 二本立てリポジトリの役割

| リポジトリ | 役割 | 書き込み主体 |
|---|---|---|
| `starrydata/FigHarvest` | 本家。プロジェクトの正本。他メンバーが参照・共有する基点 | メンテナ / 自分 (PR or 直接 push) |
| `atsumitanaka/FigHarvest` | 個人フォーク。日常の開発・実験・VPS デプロイの実体 | 自分 |

なぜ二本立てか:
- VPS へのデプロイは個人フォーク経由で機動的に回す。
- 共有・保存の責任は本家。本家に push することで他メンバーが pull できる。
- 本家に未成熟な変更を直接 push しないためのバッファ。

## 3. ローカル作業ディレクトリと remote 構成

ローカル: `~/Documents/FigHarvest`（Mac 側）

現在の remote 設定:

```text
origin      https://github.com/atsumitanaka/FigHarvest.git   (fetch/push)
starrydata  https://github.com/starrydata/FigHarvest.git     (fetch/push)
upstream    https://github.com/adityaaa-IIT-BHU/AutoLineDigitizer.git  (fetch/push)
```

- `origin` = 個人フォーク。既定の push 先。
- `starrydata` = 本家。同期用。
- `upstream` = 旧 AutoLineDigitizer の名残。FigHarvest 本流では未使用。削除せず残置。

追跡ブランチ:

```text
branch.feature/v0.9-flet-upgrade.remote = origin
branch.feature/v0.9-flet-upgrade.merge  = refs/heads/feature/v0.9-flet-upgrade
```

→ `git pull` / `git push` の既定が `origin feature/v0.9-flet-upgrade` になっている。

確認コマンド:

```bash
cd ~/Documents/FigHarvest
git remote -v
git branch --show-current
git config --get branch.feature/v0.9-flet-upgrade.remote
```

## 4. ブランチ戦略

- 本番ブランチ: `feature/v0.9-flet-upgrade`
  - 本家・フォーク・VPS すべてでこのブランチを稼働。
  - 歴史的経緯でブランチ名が `feature/` だが、実質 main 扱い。
- `main` ブランチは存在するが現役ではない。v0.9 系の開発が落ち着いて正式リリースされた段階で合流を検討する。
- 新機能や破壊的変更は、必要なら個人フォーク側で別ブランチを切り、安定確認後に `feature/v0.9-flet-upgrade` にマージ。

## 5. 更新フロー: Mac → GitHub → VPS

全体像:

```mermaid
flowchart LR
    M[Mac: ~/Documents/FigHarvest] -->|git push origin| GH1[GitHub: atsumitanaka/FigHarvest]
    GH1 -->|git pull --ff-only| VPS[Ubuntu VPS: ~/FigHarvest]
    VPS -->|systemctl restart| APP[figharvest.service]
    GH1 -.|git push starrydata| GH2[GitHub: starrydata/FigHarvest]
```

### 5.1 Mac 側: 変更を commit して push

```bash
cd ~/Documents/FigHarvest
git status
git branch --show-current               # feature/v0.9-flet-upgrade であることを確認
git diff --stat
git diff <path>                         # 差分を確認（終了は q）

# 必要なファイルのみ個別に add（git add . は避ける）
git add src/FigHarvest.py src/pages/Scopus_Filter.py

git diff --cached --stat
git commit -m 'Update FigHarvest: <変更の要点>'
git push origin feature/v0.9-flet-upgrade
```

### 5.2 VPS 側: pull して再起動

```bash
ssh <管理ユーザー>@<VPSホスト>
cd ~/FigHarvest
git status
git pull --ff-only origin feature/v0.9-flet-upgrade
git log -1 --format='%h %ci %s'          # 反映コミットを確認

# requirements.txt が変わっていたら依存を更新してから再起動
sudo systemctl restart figharvest
sudo systemctl status figharvest --no-pager
```

ブラウザから https://figharvest.starrydata2.org/ を開いて反映を確認。

### 5.3 本家にも反映（必要時のみ）

社内共有や外部公開のタイミングで本家へ:

```bash
cd ~/Documents/FigHarvest
git push starrydata feature/v0.9-flet-upgrade
```

この push は共有の意思表示なので、個人開発中の試験コミットは含めない。区切りの良い commit まで push する。

## 6. 本家 (starrydata/FigHarvest) との同期

### 6.1 本家の更新を取り込む (fetch → merge)

本家で他メンバーの変更があった場合:

```bash
cd ~/Documents/FigHarvest
git fetch starrydata
git log --oneline HEAD..starrydata/feature/v0.9-flet-upgrade   # 取り込み対象を確認
git merge starrydata/feature/v0.9-flet-upgrade
# コンフリクトが出たら解消して commit

# 取り込んだ結果を個人フォークに反映
git push origin feature/v0.9-flet-upgrade
```

直近のマージ履歴の例 (`2d262d3`):

```text
Merge branch 'feature/v0.9-flet-upgrade' of https://github.com/starrydata/FigHarvest into feature/v0.9-flet-upgrade
```

→ 本家 → フォーク方向の取り込みはこの形で残る。

### 6.2 フォークの更新を本家に送る

- 小規模・自明な変更: 直接 push で可。
  ```bash
  git push starrydata feature/v0.9-flet-upgrade
  ```
- 大きな変更・レビューが欲しい変更: GitHub 上で Pull Request。
  - Base: `starrydata/FigHarvest` の `feature/v0.9-flet-upgrade`
  - Compare: `atsumitanaka/FigHarvest` の作業ブランチ

### 6.3 両者を揃った状態に保つチェック

```bash
cd ~/Documents/FigHarvest
git fetch --all
git log --oneline origin/feature/v0.9-flet-upgrade..starrydata/feature/v0.9-flet-upgrade
git log --oneline starrydata/feature/v0.9-flet-upgrade..origin/feature/v0.9-flet-upgrade
```

両方とも空なら同期済み。片方だけ差分があれば、その方向で push / merge が必要。

## 7. コミット対象の注意点

VPS で動かすために GitHub に置くべきもの / 置かないものを明確にする。

### 7.1 置くもの

- `src/` 配下のアプリケーションコード
- `requirements.txt`、`pyproject.toml`、`config/`
- `scripts/`、`run.sh`、`install.sh` 等の運用スクリプト
- `README.md`、`CHANGELOG.md`、`SERVER_OPERATIONS_JA.md`、本書
- `docs/`（公開用の静的資料）

### 7.2 置かないもの（`.gitignore` 管理 or 手動除外）

- API キー、Basic 認証のパスワード、SSH 鍵、環境変数ファイル
- 個人のスクレイピング結果: `atsumitanaka_scopus.csv`、`atsumitanaka_scopus_meta.json`、`atsumitanaka.duckdb` 等
- セッションキャッシュ `session_cache/`、研究データ `local_kmds.json`
- 大容量のモデル重み（`models/` の中身が巨大な場合は LFS または非公開ストレージ）
- サーバー固有の設定（Nginx 設定ファイル、systemd unit）

### 7.3 コミット前の確認

```bash
git status
git diff --cached --stat
git ls-files --others --exclude-standard | head -50   # 未追跡ファイルの確認
```

`git add .` は避け、ファイル名を指定して add する。研究データ・資格情報の混入事故を物理的に防ぐ。

## 8. トラブル対応

### 8.1 VPS で `git pull --ff-only` が失敗する

- 原因: VPS 側に未コミットの変更がある、または非 fast-forward なコミット差分がある。
- 対処:
  ```bash
  cd ~/FigHarvest
  git status                        # 変更内容を確認
  git stash                         # 一時退避（必要時）
  git pull --ff-only origin feature/v0.9-flet-upgrade
  git stash pop                     # 退避を戻す（必要時）
  ```
- `git reset --hard` は最終手段。実行前に `git stash` か別ブランチ退避で保全する。

### 8.2 Mac で `git push origin` が rejected

- 原因: リモートに自分以外の push がある（本家からの逆流など）。
- 対処:
  ```bash
  git fetch origin
  git log --oneline HEAD..origin/feature/v0.9-flet-upgrade
  git merge origin/feature/v0.9-flet-upgrade   # または git rebase
  git push origin feature/v0.9-flet-upgrade
  ```

### 8.3 本家とフォークが分岐してしまった

- 片側にしかない commit が多数ある場合は、GitHub 上の Pull Request を介して整理するのが安全。
- ローカルで `git merge` して大量のコンフリクトを解消するより、PR の UI で確認したほうが見通しが良い。

### 8.4 VPS 側で古いコードが動いている

- 確認:
  ```bash
  cd ~/FigHarvest
  git log -1 --format='%h %ci %s'
  sudo systemctl status figharvest --no-pager
  ```
- 対処:
  ```bash
  sudo systemctl restart figharvest
  ```
- ブラウザキャッシュで古く見えることもある。ハードリロード（Mac: Cmd+Shift+R）で確認。

## 9. 参照リンクと関連ファイル

- 本家 GitHub: https://github.com/starrydata/FigHarvest
- 個人フォーク GitHub: https://github.com/atsumitanaka/FigHarvest
- 公開サイト: https://figharvest.starrydata2.org/
- Mac 側リポジトリ: `~/Documents/FigHarvest`
- VPS 側リポジトリ: `~/FigHarvest`（Ubuntu）
- サーバー構築マニュアル: `~/Documents/FigHarvest/SERVER_OPERATIONS_JA.md`
- 変更履歴: `~/Documents/FigHarvest/CHANGELOG.md`
- README: `~/Documents/FigHarvest/README.md`
- 構築記録: `~/Documents/FigHarvest/ローカルPC保存用・完全記録版_FigHarvest_完全記録版_20261224.md`
