# =====================================================================
#  analysis.R : 폴더의 엑셀/CSV 파일을 읽어 앱에 필요한 모든 결과를 계산
#  - app.R 이 실행될 때 자동으로 불러와집니다 (R/ 폴더의 파일은 Shiny가 자동 source)
#  - 계산 결과는 cache/results.rds 에 저장되고, 앱은 이 캐시가 있으면 그대로 읽습니다
#  - 엑셀 원본은 앱 폴더 옆 pre_final_10_data 폴더에 있습니다 (DATA_DIR)
# =====================================================================

suppressPackageStartupMessages({
  library(readxl)
})

# ---- 18개 감정 (앞 10개 = 긍정, 뒤 8개 = 부정) -------------------------
EMO <- c("평온", "몽환", "로맨틱", "진심", "희망", "행복", "쾌활", "신남", "흥분", "자신감",
         "분노", "공격적", "불안", "비관", "우울", "슬픔", "비탄·이별", "생각에 잠김·그리움")
POS <- EMO[1:10]

# ---- 사용하는 입력 파일 ----------------------------------------------
FILES <- c(
  counts = "song_emotion_counts_final.xlsx",     # 노래별 18개 감정 원 횟수 + 한국어/영어 가사 단어 수
  logv   = "song_emotion_counts_log.xlsx",       # 노래별 18개 감정 로그 보정 값
  forms  = "song_x_emotion_word_forms_log.xlsx", # 노래 x 감정 단어 형태별 로그 값 (ko:/en: 열)
  endict = "english_keywords_18.csv",            # 영어 감정 단어 형태 → 감정
  kodict = "emotion_keywords_18.csv"             # 한국어 감정 단어 목록 (대표 단어 표에만 사용)
)

# 엑셀 원본이 있는 폴더 (앱 폴더 기준 상대 경로). 캐시를 다시 만들 때만 씁니다.
D1_DATA_DIR <- "data"   # merged app: Excel sources are in data/ (renamed so it does not clash with the main app's DATA_DIR)

# ---- 작은 도우미 함수 --------------------------------------------------
row_share <- function(V) { t <- rowSums(V); V / ifelse(t > 0, t, 1) }

# 베이지안 스무딩: (값 + a × 기준 비율) / (곡 전체 값 + a)
# prior = "group"  : 멜론은 멜론 평균, 빌보드는 빌보드 평균
# prior = "overall": 두 차트를 합친 전체 평균
smooth_mat <- function(V, grp, a = 2, prior = "group") {
  S <- row_share(V); t <- rowSums(V); out <- V
  for (g in unique(grp)) {
    m <- grp == g
    p <- if (prior == "group") colMeans(S[m & t > 0, , drop = FALSE]) else colMeans(S[t > 0, , drop = FALSE])
    out[m, ] <- sweep(sweep(V[m, , drop = FALSE], 2, a * p, "+"), 1, t[m] + a, "/")
  }
  out
}

# 회귀 y ~ year(10년 단위) + 통제변수 → year 계수(10년당 변화)와 p값
year_slope <- function(y, year, ctrl = NULL) {
  y10 <- (year - 2015.5) / 10
  X <- if (is.null(ctrl)) data.frame(y10 = y10) else data.frame(y10 = y10, ctrl)
  fit <- summary(lm(y ~ ., data = cbind(y = y, X)))$coefficients
  c(slope = fit["y10", 1], p = fit["y10", 4], t = fit["y10", 3])
}
trend_table <- function(S, year, ctrl = NULL) {
  r <- t(sapply(seq_len(ncol(S)), function(j) year_slope(S[, j], year, ctrl)))
  data.frame(emotion = EMO, slope = r[, "slope"], p = r[, "p"], t = r[, "t"],
             q = p.adjust(r[, "p"], "BH"), row.names = NULL)
}
cosine_dist <- function(a, b) 1 - sum(a * b) / sqrt(sum(a^2) * sum(b^2))
norm_rows <- function(M) M / sqrt(rowSums(M^2))
jaccard <- function(A, B) mean(sapply(seq_len(nrow(A)), function(i) length(intersect(A[i, ], B[i, ])) / length(union(A[i, ], B[i, ]))))

# =====================================================================
run_analysis <- function(dir = ".", data_dir = D1_DATA_DIR) {
  # 파일은 data_dir에서 먼저 찾고, 없으면 앱 폴더(dir)에서 찾습니다
  fp <- function(k) { f <- file.path(c(data_dir, dir), FILES[[k]]); f <- f[file.exists(f)]
    if (!length(f)) stop("입력 파일이 없습니다: ", FILES[[k]], " (", data_dir, " 또는 앱 폴더)"); f[1] }
  counts <- as.data.frame(read_excel(fp("counts")))
  logv   <- as.data.frame(read_excel(fp("logv")))
  forms  <- as.data.frame(read_excel(fp("forms")))
  endict <- read.csv(fp("endict"), fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE)
  kodict <- read.csv(fp("kodict"), fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE)
  stopifnot(all(counts$uid == logv$uid), all(counts$uid == forms$uid))

  R <- as.matrix(counts[, EMO]); L <- as.matrix(logv[, EMO])

  # 영어 감정 값: en: 형태 열을 영어 사전으로 감정에 배정 (한 형태가 여러 감정이면 모두에 더함)
  EN <- matrix(0, nrow(L), length(EMO), dimnames = list(NULL, EMO))
  for (cn in grep("^en:", names(forms), value = TRUE)) {
    cats <- unique(endict$category_ko[endict$form == sub("^en:", "", cn)])
    for (e in cats) EN[, e] <- EN[, e] + forms[[cn]]
  }
  KO <- pmax(L - EN, 0)                              # 한국어 감정 값 = 전체 − 영어

  # ---- 데이터 개요 (거르기 전) ----
  ov_raw <- list(melon = sum(counts$source == "melon"), billboard = sum(counts$source == "billboard"),
                 melon_pop = sum(counts$source == "melon" & counts$category == "Pop"),
                 zero_M = sum(counts$source == "melon" & counts$category != "Pop" & rowSums(L) == 0),
                 zero_B = sum(counts$source == "billboard" & rowSums(L) == 0),
                 ko_forms = sum(grepl("^ko:", names(forms))), en_forms = sum(grepl("^en:", names(forms))))
  # 감정별 대표 단어: 가사에서 많이 나온 순서 (영어는 lemma, 한국어는 사전의 match_key로 시작하는 형태 합)
  fsum <- colSums(forms[, grep("^(ko|en):", names(forms))])
  dict_tab <- do.call(rbind, lapply(EMO, function(e) {
    en_l <- unique(endict$lemma[endict$category_ko == e])
    en_f <- sapply(en_l, function(l) sum(fsum[paste0("en:", endict$form[endict$category_ko == e & endict$lemma == l])], na.rm = TRUE))
    kd <- kodict[kodict$category_ko == e, ]
    ko_f <- sapply(kd$match_key, function(k) sum(fsum[startsWith(names(fsum), paste0("ko:", k))]))
    data.frame(emotion = e, eng_name = endict$category[endict$category_ko == e][1],
               ko_n = length(unique(kd$korean)), en_n = length(en_l),
               ko_top = paste(head(kd$korean[order(-ko_f)][ko_f[order(-ko_f)] > 0], 3), collapse = ", "),
               en_top = paste(head(names(sort(en_f, decreasing = TRUE))[sort(en_f, decreasing = TRUE) > 0], 3), collapse = ", "))
  }))

  # 분석 대상: 멜론의 해외 Pop 곡 제외, 감정 단어가 1개 이상인 곡
  keep <- !(counts$source == "melon" & counts$category == "Pop") & rowSums(L) > 0
  meta <- counts[keep, c("uid", "source", "year", "rank", "title", "artist", "category", "eng_pct", "n_ko_words", "n_en_words")]
  R <- R[keep, ]; L <- L[keep, ]; EN <- EN[keep, ]; KO <- KO[keep, ]
  G <- ifelse(meta$source == "melon", "M", "B"); Y <- meta$year; M <- G == "M"; B <- !M
  NR <- rowSums(R); eng <- meta$eng_pct; words <- meta$n_ko_words + meta$n_en_words
  yrs <- 2006:2025

  SG <- smooth_mat(L, G, 2, "group")      # 차트별 경향 분석용
  SO <- smooth_mat(L, G, 2, "overall")    # 두 차트 비교용

  out <- list(EMO = EMO, n = c(M = sum(M), B = sum(B)), years = yrs, overview = ov_raw, dict = dict_tab)

  # ---------------- ① 데이터 보정 ----------------
  stage_sum <- function(S) lapply(c(M = "M", B = "B"), function(g) {
    s <- S[G == g, ]; top <- apply(s, 1, max)
    list(mean = colMeans(s), mt = mean(top), n70 = sum(top >= .7), n100 = sum(top > .9999))
  })
  imax <- which.max(apply(R, 1, max))
  out$corr <- list(raw = stage_sum(row_share(R)), log = stage_sum(row_share(L)), sm = stage_sum(SG),
                   med_words = c(M = median(NR[M]), B = median(NR[B])),
                   few = c(M = mean(NR[M] <= 3), B = mean(NR[B] <= 3)),
                   max_rep = list(n = max(R[imax, ]), emo = EMO[which.max(R[imax, ])], title = meta$title[imax], artist = meta$artist[imax]))

  # ---------------- ② 수렴하는가 ----------------
  pO <- colMeans(SO)
  Tko <- rowSums(KO); mko <- M & Tko > 0
  SK <- sweep(sweep(KO, 2, 2 * pO, "+"), 1, Tko + 2, "/")
  conv <- data.frame(year = yrs, full = NA, ko = NA, k0 = NA)
  for (i in seq_along(yrs)) {
    y <- yrs[i]; bm <- colMeans(SO[B & Y == y, ])
    conv$full[i] <- cosine_dist(colMeans(SO[M & Y == y, ]), bm)
    conv$ko[i]   <- cosine_dist(colMeans(SK[mko & Y == y, ]), bm)
    k0 <- M & Y == y & eng <= 0
    conv$k0[i]   <- if (sum(k0) >= 5) cosine_dist(colMeans(SO[k0, , drop = FALSE]), bm) else NA
  }
  ctr <- function(v) { f <- summary(lm(v ~ yrs))$coefficients; c(slope = f[2, 1] * 10, p = f[2, 4]) }
  out$conv <- list(tab = conv, full = ctr(conv$full), ko = ctr(conv$ko), k0 = ctr(conv$k0),
                   ymK = t(sapply(yrs, function(y) colMeans(SO[M & Y == y, ]))),   # 연도별 K-pop 평균 (전체 평균 기준 스무딩)
                   ymB = t(sapply(yrs, function(y) colMeans(SO[B & Y == y, ]))))   # 연도별 빌보드 평균
  # ②-b 누가 움직였나: 각 차트의 그 해 평균을 '상대 차트의 20년 평균'과 비교
  bAll <- colMeans(SO[B, ]); kAll <- colMeans(SO[M, ])
  movK <- sapply(yrs, function(y) cosine_dist(colMeans(SO[M & Y == y, ]), bAll))
  movB <- sapply(yrs, function(y) cosine_dist(colMeans(SO[B & Y == y, ]), kAll))
  out$moved <- list(tab = data.frame(year = yrs, K = movK, B = movB), K = ctr(movK), B = ctr(movB))

  gap <- sapply(EMO, function(e) c(early = mean(SO[M & Y <= 2010, e]) - mean(SO[B & Y <= 2010, e]),
                                   late  = mean(SO[M & Y >= 2021, e]) - mean(SO[B & Y >= 2021, e])))
  out$gap <- data.frame(emotion = EMO, early = gap["early", ], late = gap["late", ], row.names = NULL)

  # ---------------- ③-1 K-pop 경향 ----------------
  base <- trend_table(SG[M, ], Y[M])
  rob <- list(trend_table(smooth_mat(L, G, 1)[M, ], Y[M]), trend_table(smooth_mat(L, G, 3)[M, ], Y[M]),
              trend_table(SG[M & NR > 3, ], Y[M & NR > 3]))
  base$holds <- sapply(seq_along(EMO), function(j) all(sapply(rob, function(r) r$q[j] < .05 && sign(r$slope[j]) == sign(base$slope[j]))))
  ym <- sapply(EMO, function(e) sapply(yrs, function(y) mean(SG[M & Y == y, e])))
  topM <- apply(SG[M, ], 1, which.max)
  topE <- tabulate(apply(SG[M & Y <= 2010, ], 1, which.max), 18) / sum(M & Y <= 2010)
  topL <- tabulate(apply(SG[M & Y >= 2021, ], 1, which.max), 18) / sum(M & Y >= 2021)
  pos <- rowSums(SG[, POS])
  out$kpop <- list(trend = base, ym = ym, mean = colMeans(SG[M, ]), top = tabulate(topM, 18) / sum(M),
                   top_early = topE, top_late = topL, pos_mean = mean(pos[M]),
                   pos_trend = year_slope(pos[M], Y[M]))
  # 단어 변화 (‘사랑’, ‘눈물’으로 시작하는 한국어 형태의 곡당 로그 값 합)
  fk <- forms[keep, ]
  wsum <- function(pref, rows) mean(rowSums(fk[rows, grep(paste0("^ko:", pref), names(fk)), drop = FALSE]))
  out$words <- data.frame(word = c("사랑", "눈물"),
                          early = c(wsum("사랑", M & Y <= 2010), wsum("눈물", M & Y <= 2010)),
                          late  = c(wsum("사랑", M & Y >= 2021), wsum("눈물", M & Y >= 2021)))

  # ---------------- ③-1 교란 변수 ----------------
  cand <- list(eng = eng[M] / 100, len = log(NR[M]), words = log(words[M]))
  raw_x <- list(eng = eng, len = NR, words = words)
  sig_base <- which(base$q < .05)
  eng_tr <- trend_table(SG[M, ], Y[M], data.frame(eng = cand$eng))
  valid <- lapply(names(cand), function(k) {
    x <- cand[[k]]
    cy <- cor.test(Y[M], x, method = "spearman", exact = FALSE)
    ce <- lapply(EMO, function(e) suppressWarnings(cor.test(x, SG[M, e], method = "spearman", exact = FALSE)))
    rho <- sapply(ce, `[[`, "estimate"); pv <- sapply(ce, `[[`, "p.value")
    tr <- trend_table(SG[M, ], Y[M], data.frame(x = x))
    both <- if (k == "eng") tr else trend_table(SG[M, ], Y[M], data.frame(eng = cand$eng, x = x))
    yv <- raw_x[[k]][M]
    list(rho_year = unname(cy$estimate), p_year = cy$p.value, nsig = sum(pv < .05), nsig_emo = EMO[pv >= .05],
         top = data.frame(emotion = EMO, rho = rho)[order(-abs(rho)), ][1:3, ],
         lost = EMO[sig_base[tr$q[sig_base] >= .05]],
         extra_after_eng = setdiff(EMO[sig_base[both$q[sig_base] >= .05]], EMO[sig_base[eng_tr$q[sig_base] >= .05]]),
         ym = sapply(yrs, function(y) mean(raw_x[[k]][M & Y == y])),
         slope = summary(lm(yv ~ Y[M]))$coefficients[2, 1] * 10,
         trend = tr)
  })
  names(valid) <- names(cand)
  # ②-1 설명용: 영어 비율 구간별 감정 평균
  bq <- cut(eng[M], c(-1, 0.001, 10, 25, 50, 101), labels = c("0%", "0~10%", "10~25%", "25~50%", "50% 이상"))
  EB <- c("신남", "자신감", "슬픔", "행복", "평온")
  out$engbuck <- do.call(rbind, lapply(levels(bq), function(b) { m <- which(bq == b)
    cbind(data.frame(bucket = b, n = length(m)),
          as.data.frame(as.list(colMeans(SG[M, ][m, EB, drop = FALSE])), check.names = FALSE)) }))

  Ls <- row_share(L); m4 <- M & NR >= 4
  valid$len$unsmoothed <- sapply(c("신남", "공격적", "자신감"), function(e) unname(cor(log(NR[m4]), Ls[m4, e], method = "spearman")))
  valid$words$rho_eng <- unname(cor(eng[M], words[M], method = "spearman"))
  ctl_all <- trend_table(SG[M, ], Y[M], data.frame(eng = cand$eng, len = cand$len))
  out$conf <- list(valid = valid, ctl = list(eng = eng_tr, all = ctl_all), sig_base = sig_base,
                   pos_eng = year_slope(pos[M], Y[M], data.frame(eng = cand$eng)),
                   pos_all = year_slope(pos[M], Y[M], data.frame(eng = cand$eng, len = cand$len)))

  # ---------------- ① 매개 효과 분해: 총효과 = 직접효과 + 간접효과(영어 경로) ----------------
  y10M <- (Y[M] - 2015.5) / 10; engM <- eng[M] / 100; SGM <- SG[M, ]; nM <- sum(M)
  med_fit <- function(ix) rbind(total  = qr.coef(qr(cbind(1, y10M[ix])), SGM[ix, ])[2, ],
                                direct = qr.coef(qr(cbind(1, y10M[ix], engM[ix])), SGM[ix, ])[2, ])
  md <- med_fit(seq_len(nM)); ind <- md["total", ] - md["direct", ]
  set.seed(7); bmat <- replicate(400, { r <- med_fit(sample.int(nM, nM, TRUE)); r["total", ] - r["direct", ] })
  out$med <- data.frame(emotion = EMO, total = md["total", ], direct = md["direct", ], indirect = ind,
                        lo = apply(bmat, 1, quantile, .025), hi = apply(bmat, 1, quantile, .975),
                        ratio = ifelse(abs(md["total", ]) > 2e-4, ind / md["total", ], NA_real_),
                        q_total = base$q, q_direct = eng_tr$q, row.names = NULL)
  # 긍정 감정 합계도 같은 방식으로
  pm <- pos[M]
  out$med_pos <- c(total = unname(year_slope(pm, Y[M])["slope"]), direct = unname(out$conf$pos_eng["slope"]))

  # ---------------- ④ 언어별 분업: 부분 거리 (기간별) ----------------
  shr <- function(X, m) { v <- colSums(X[m, , drop = FALSE]); v / sum(v) }
  PER <- list("2006–10" = Y <= 2010, "2011–15" = Y > 2010 & Y <= 2015,
              "2016–20" = Y > 2015 & Y <= 2020, "2021–25" = Y >= 2021)
  out$partdist <- do.call(rbind, lapply(names(PER), function(k) { m <- PER[[k]]; bb <- shr(L, B & m)
    data.frame(period = k, eng_share = sum(EN[M & m, ]) / sum(L[M & m, ]),
               en = cosine_dist(shr(EN, M & m), bb), ko = cosine_dist(shr(KO, M & m), bb),
               full = cosine_dist(shr(L, M & m), bb), row.names = NULL) }))

  # ---------------- ④-b 반사실: 영어 비중만 2006–10 수준으로 되돌리면 ----------------
  # K-pop 전체 감정 = 영어 비중 × 영어 부분 + (1 − 영어 비중) × 한국어 부분  (항등식)
  # 영어 부분·한국어 부분은 그대로 두고 섞는 비율만 첫 기간 값으로 바꿔 거리를 다시 잰다.
  s0 <- sum(EN[M & PER[[1]], ]) / sum(L[M & PER[[1]], ])
  out$cf <- do.call(rbind, lapply(names(PER), function(k) { m <- PER[[k]]; bb <- shr(L, B & m)
    s <- sum(EN[M & m, ]) / sum(L[M & m, ]); en <- shr(EN, M & m); ko <- shr(KO, M & m)
    data.frame(period = k, eng_share = s, actual = cosine_dist(s * en + (1 - s) * ko, bb),
               frozen = cosine_dist(s0 * en + (1 - s0) * ko, bb), row.names = NULL) }))
  out$cf_s0 <- s0

  # 감정별: 영어 비중을 고정했을 때 vs 실제 (마지막 기간) — 어떤 감정이 움직였나
  mL <- PER[[length(PER)]]; bbL <- shr(L, B & mL)
  enL <- shr(EN, M & mL); koL <- shr(KO, M & mL); sL <- sum(EN[M & mL, ]) / sum(L[M & mL, ])
  actL <- sL * enL + (1 - sL) * koL; frzL <- s0 * enL + (1 - s0) * koL
  out$cfemo <- data.frame(emotion = EMO, bb = bbL, frozen = frzL, actual = actL,
                          closed = abs(frzL - bbL) - abs(actL - bbL), row.names = NULL)

  # ---------------- ⑤ 강건성: 후렴 단어(love/사랑) 제외, 로맨틱 감정 제외 ----------------
  fk <- forms[keep, ]
  lovE <- paste0("en:", c("love", "in love", "loving", "loved", "lover", "lovers", "loves", "babe"))
  lovK <- grep("^ko:사랑", names(fk), value = TRUE)
  subE <- matrix(0, nrow(L), length(EMO), dimnames = list(NULL, EMO)); subA <- subE
  for (cn in intersect(lovE, names(fk)))
    for (ee in unique(endict$category_ko[endict$form == sub("^en:", "", cn)])) { subE[, ee] <- subE[, ee] + fk[[cn]]; subA[, ee] <- subA[, ee] + fk[[cn]] }
  for (cn in lovK) subA[, "로맨틱"] <- subA[, "로맨틱"] + fk[[cn]]
  # 거리 추세는 1-2 그래프와 같은 방식(곡별 스무딩 비율의 평균), 부분 거리는 2-2와 같은 방식(단어 값 합계)
  rob_one <- function(Lx, ENx, KOx, ok) {
    Sx <- smooth_mat(Lx[ok, , drop = FALSE], G[ok], 2, "overall"); Mx <- M[ok]; Yx <- Y[ok]
    dy <- sapply(yrs, function(y) cosine_dist(colMeans(Sx[Mx & Yx == y, , drop = FALSE]), colMeans(Sx[!Mx & Yx == y, , drop = FALSE])))
    list(tab = data.frame(year = yrs, d = dy), tr = ctr(dy),
         en = cosine_dist(shr(ENx, M & ok), shr(Lx, B & ok)), ko = cosine_dist(shr(KOx, M & ok), shr(Lx, B & ok)),
         full = cosine_dist(shr(Lx, M & ok), shr(Lx, B & ok)),
         prof = rbind(en = shr(ENx, M & ok), ko = shr(KOx, M & ok), bb = shr(Lx, B & ok)))
  }
  L2 <- pmax(L - subA, 0); EN2 <- pmax(EN - subE, 0)
  J <- EMO != "로맨틱"
  out$robust <- list(
    base = rob_one(L, EN, KO, rep(TRUE, nrow(L))),
    nolove = rob_one(L2, EN2, pmax(L2 - EN2, 0), rowSums(L2) > 0),
    norom = rob_one(L[, J, drop = FALSE], EN[, J, drop = FALSE], KO[, J, drop = FALSE], rowSums(L[, J]) > 0),
    emo_norom = EMO[J], n_love = c(M = sum(subA[M, ]), B = sum(subA[B, ])))

  # 영어 비율 구간
  bk <- list("K-pop 영어 0%" = M & eng <= 0, "K-pop 영어 0–50%" = M & eng > 0 & eng < 50,
             "K-pop 영어 50% 이상" = M & eng >= 50, "빌보드" = B)
  out$bucket <- list(n = sapply(bk, sum), prof = t(sapply(bk, function(m) colMeans(SO[m, ]))),
                     pos = sapply(bk, function(m) mean(rowSums(SO[m, POS]))))
  rb <- list("영어 1% 미만" = M & eng < 1, "영어 1–30%" = M & eng >= 1 & eng < 30, "영어 30% 이상" = M & eng >= 30)
  out$rom_bucket <- data.frame(group = names(rb), n = sapply(rb, sum),
                               t(sapply(rb, function(m) year_slope(SG[m, "로맨틱"], Y[m])[c("slope", "p")])), row.names = NULL)

  # ---------------- K-pop 속 영어 가사의 감정 ----------------
  en_share <- colSums(EN[M, ]) / colSums(L[M, ])
  prof <- rbind(en = colSums(EN[M, ]) / sum(EN[M, ]), ko = colSums(KO[M, ]) / sum(KO[M, ]), bb = colSums(L[B, ]) / sum(L[B, ]))
  out$engemo <- list(share = en_share, total = sum(EN[M, ]) / sum(L[M, ]), prof = prof,
                     d_en = cosine_dist(prof["en", ], prof["bb", ]), d_ko = cosine_dist(prof["ko", ], prof["bb", ]),
                     yr = sapply(yrs, function(y) sum(EN[M & Y == y, ]) / sum(L[M & Y == y, ])))

  # ---------------- ③-2 두 차트 비교 ----------------
  cmp_fn <- function(S, sub = rep(TRUE, nrow(S))) {
    r <- t(sapply(EMO, function(e) {
      a <- S[M & sub, e]; b <- S[B & sub, e]; w <- wilcox.test(a, b, exact = FALSE)
      c(diff = mean(a) - mean(b), p = w$p.value, r = 2 * unname(w$statistic) / (length(a) * length(b)) - 1)
    }))
    data.frame(emotion = EMO, r, q = p.adjust(r[, "p"], "BH"), row.names = NULL)
  }
  cmp <- cmp_fn(SO)
  robc <- list(cmp_fn(smooth_mat(L, G, 1, "overall")), cmp_fn(smooth_mat(L, G, 3, "overall")), cmp_fn(SO, NR > 3))
  cmp$holds <- sapply(seq_along(EMO), function(j) all(sapply(robc, function(r) r$q[j] < .05 && sign(r$diff[j]) == sign(cmp$diff[j]))))
  cmp$M <- colMeans(SO[M, ]); cmp$B <- colMeans(SO[B, ])
  out$cmp <- cmp
  out$pos_cmp <- c(M = mean(rowSums(SO[M, POS])), B = mean(rowSums(SO[B, POS])))

  # ---------------- 추천 방법 검증 / 연결 가능성 ----------------
  rec_top <- function(S, method, seed) {
    Q <- S[B, ]; C <- S[M, ]
    sim <- switch(method,
      cos = norm_rows(Q) %*% t(norm_rows(C)),
      top12 = { oq <- t(apply(Q, 1, order, decreasing = TRUE))[, 1:2]; oc <- t(apply(C, 1, order, decreasing = TRUE))[, 1:2]
                outer(oq[, 1], oc[, 1], "==") * 2 + outer(oq[, 2], oc[, 2], "==") },
      hyb = norm_rows(Q) %*% t(norm_rows(C)) + outer(max.col(Q, "first"), max.col(C, "first"), "==") * 10)
    set.seed(seed); noise <- matrix(runif(length(sim)) * 1e-9, nrow(sim))
    list(sim = sim, top = t(apply(sim + noise, 1, function(v) order(v, decreasing = TRUE)[1:5])))
  }
  Qn <- norm_rows(SO[B, ]); Cn <- norm_rows(SO[M, ]); CD <- 1 - Qn %*% t(Cn)
  qa <- max.col(SO[B, ], "first"); ca <- max.col(SO[M, ], "first")
  q2 <- apply(SO[B, ], 1, function(v) order(v, decreasing = TRUE)[2]); c2 <- apply(SO[M, ], 1, function(v) order(v, decreasing = TRUE)[2])
  mets <- list(); tops <- list()
  for (mth in c("cos", "top12", "hyb")) {
    rt <- rec_top(SO, mth, 1); top <- rt$top; tops[[mth]] <- top
    ties <- apply(rt$sim, 1, function(v) sum(abs(v - max(v)) < 1e-9))
    hub <- tabulate(top, sum(M))
    mets[[mth]] <- list(same1 = mean(ca[top] == qa), same12 = mean(ca[top] == qa & c2[top] == q2),
      dist = mean(CD[cbind(rep(seq_len(nrow(top)), 5), as.vector(top))]), ties = median(ties), ties_mean = mean(ties),
      jac1 = jaccard(top, rec_top(smooth_mat(L, G, 1, "overall"), mth, 2)$top),
      jac3 = jaccard(top, rec_top(smooth_mat(L, G, 3, "overall"), mth, 3)$top),
      jac_tie = jaccard(top, rec_top(SO, mth, 9)$top),
      cover = mean(hub > 0), maxhub = max(hub), hub_song = paste0(meta$artist[M][which.max(hub)], " ‘", meta$title[M][which.max(hub)], "’"),
      eng = mean(eng[M][top]))
  }
  ov <- outer(names(tops), names(tops), Vectorize(function(a, b) jaccard(tops[[a]], tops[[b]])))
  dimnames(ov) <- list(names(tops), names(tops))
  out$methods <- list(m = mets, overlap = ov, rand = mean(CD), engM = mean(eng[M]))

  BB <- 1 - Qn %*% t(Qn); diag(BB) <- Inf
  nm <- apply(CD, 1, function(v) mean(sort(v)[1:5])); nb <- apply(BB, 1, function(v) mean(sort(v)[1:5]))
  cov <- do.call(rbind, lapply(seq_along(EMO), function(j) {
    m <- qa == j; if (!any(m)) return(NULL)
    data.frame(emotion = EMO[j], n = sum(m), melon = mean(nm[m]), bb = mean(nb[m]), ratio = mean(nm[m]) / mean(nb[m]), mel_n = sum(ca == j))
  }))
  hub <- tabulate(tops$hyb, sum(M)); Ym <- Y[M]; em <- eng[M]
  fit0 <- summary(lm(hub ~ I((Ym - 2015.5) / 10)))$coefficients; fit1 <- summary(lm(hub ~ I((Ym - 2015.5) / 10) + em))$coefficients
  per <- list(c(2006, 2012), c(2013, 2019), c(2020, 2025)); Yb <- Y[B]; recy <- matrix(Ym[tops$hyb], ncol = 5)
  simv <- (Qn %*% t(Cn))
  period <- do.call(rbind, lapply(per, function(p) {
    q <- Yb >= p[1] & Yb <= p[2]
    sup <- sapply(per, function(pp) mean(recy[q, ] >= pp[1] & recy[q, ] <= pp[2]))
    data.frame(period = paste0(p[1], "–", p[2]), n = sum(q), ratio = mean(nm[q]) / mean(nb[q]),
               sim = mean(simv[q, , drop = FALSE][cbind(rep(seq_len(sum(q)), 5), as.vector(tops$hyb[q, ]))]),
               s1 = sup[1], s2 = sup[2], s3 = sup[3])
  }))
  out$link <- list(cov = cov, song = data.frame(q = EMO[qa], nm = nm, nb = nb), all = c(nm = mean(nm), nb = mean(nb)),
                   rate = sapply(yrs, function(y) mean(hub[Ym == y])),
                   yr = c(slope = fit0[2, 1], t = fit0[2, 3], p = fit0[2, 4], t_adj = fit1[2, 3]),
                   eng = data.frame(group = c("영어 0%", "영어 0–50%", "영어 50% 이상"),
                                    n = c(sum(em <= 0), sum(em > 0 & em < 50), sum(em >= 50)),
                                    rate = c(mean(hub[em <= 0]), mean(hub[em > 0 & em < 50]), mean(hub[em >= 50]))),
                   period = period, melon_share = sapply(per, function(p) mean(Ym >= p[1] & Ym <= p[2])))

  # 추천 K-pop 5곡 vs 가장 비슷한 빌보드 5곡 (곡마다)
  S1 <- Qn %*% t(Cn); S2 <- Qn %*% t(Qn); diag(S2) <- -Inf
  k5 <- tops$hyb; b5 <- t(apply(S2, 1, function(v) order(v, decreasing = TRUE)[1:5]))
  ks <- matrix(S1[cbind(rep(seq_len(nrow(k5)), 5), as.vector(k5))], ncol = 5); bs <- matrix(S2[cbind(rep(seq_len(nrow(b5)), 5), as.vector(b5))], ncol = 5)
  out$valid <- list(k5 = k5, b5 = b5, ks = ks, bs = bs, k_mean = mean(ks), b_mean = mean(bs), share_k_ge_b = mean(rowMeans(ks) >= rowMeans(bs)))

  # ---------------- 추천 화면용 데이터 ----------------
  out$songs <- list(B = cbind(meta[B, c("title", "artist", "year")], SO[B, ]),
                    M = cbind(meta[M, c("title", "artist", "year", "eng_pct")], SO[M, ]),
                    enM = EN[M, ], koM = KO[M, ])   # 추천 설명용: 곡별 영어/한국어 감정 로그 값
  out$built <- Sys.time()
  out
}

# cache/results.rds가 있으면 그대로 읽습니다 (배포 서버에서는 엑셀 원본 없이 이 캐시만 씁니다).
# 분석을 다시 계산하려면 cache/results.rds를 지우고 앱을 실행하세요. 그러면 DATA_DIR의 엑셀로 새로 만듭니다.
load_results <- function(dir = ".", data_dir = D1_DATA_DIR) {
  cache <- file.path(dir, "cache", "results.rds")
  if (file.exists(cache)) return(readRDS(cache))
  r <- run_analysis(dir, data_dir)
  dir.create(dirname(cache), showWarnings = FALSE); saveRDS(r, cache)
  r
}
