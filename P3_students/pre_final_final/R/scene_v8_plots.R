# =====================================================================
#  장면 분석 그래프 v8 (이해하기 쉽게 다시 만든 ④–⑥, 들어가기, 부록)
#  - 통일 기준: 2006–10 대 2021–25, 감정 단어 기준 장면 비중, 팝송과의 차이 = 제곱합
#  - 데이터: scene_data/의 scene_*.csv(기존)와 v8_*.csv(새로 계산한 표, Python으로 미리 계산, 가사 원문 없음)
#  - 사용: V8$g4_1_share() 처럼 부르면 ggplot 그림을 돌려줌. 화면 크기는 V8_H(인치 × 96 = 픽셀 높이)
# =====================================================================
V8 <- local({
  # 공통 색과 테마 (이 안에서만 쓰는 이름이라 앱의 다른 변수와 겹치지 않음)
  GRAY <- "#c9ccd2"; INK <- SCOL[["ink"]]; ORG <- SCOL[["ko"]]; BLU <- SCOL[["en"]]; NAT <- SCOL[["nat"]]
  thm <- function() sc_theme(14) + theme(plot.title = element_text(face = "bold", size = 15), plot.subtitle = element_text(colour = "#5b606a", size = 12),
                                          axis.text.y = element_text(size = 13, colour = INK))
  dir_axis <- function(lo, hi, y, left = "← moves K-pop away from pop", right = "moves K-pop closer to pop →") list(
    annotate("text", x = lo, y = y, label = left, hjust = 0, family = KFONT, size = 3.7, colour = "#8a8f99", fontface = "bold"),
    annotate("text", x = hi, y = y, label = right, hjust = 1, family = KFONT, size = 3.7, colour = ORG, fontface = "bold"))
  S <- SC$scenes; S <- S[S$scene != "기타", ]
  # 기여(줄어든 차이 100% 중 %)를 '팝송과의 차이 점수(2006–10년 = 100)'로 바꾸는 배율: 줄어든 점수 = 100 − 47 = 53.3
  PTF <- 1 - SC_SUM[["dist_2021_25"]] / SC_SUM[["dist_2006_10"]]
  PT <- function(x) x * PTF
  # 그래프 안 장면 이름: 영어(위) + 한국어(아래) 두 줄. 영어 이름이 없는 칸(All K-pop 등)은 그대로
  sc2 <- function(x) { x <- as.character(x); e <- c(SCN_EN, "이별 3개 장면" = "3 breakup scenes")[x]; ifelse(is.na(e), x, paste0(e, "\n", x)) }
  SCY <- theme(axis.text.y = element_text(lineheight = .9))
  # 폭포 그래프: 시작 막대(100) → 화살표(차이 변화) → 끝 막대. 아래로 = 차이를 줄임(팝송과 가까워짐), 위로 = 키움
  wf <- function(lab, d, cols, end_lab, end_col, dig = 0, ylab = "Emotion gap with pop songs\n(2006–10 = 100, 0 = same as pop)", start_lab = "2006–10", end_note = "Total", note_size = 4.4) {
    n <- length(d); lv <- 100 + cumsum(c(0, d)); st <- lv[1:n]; en <- lv[2:(n + 1)]; endv <- en[n]
    k <- c(start_lab, lab, end_lab); hd <- 5; aw <- .2; hw <- .36
    ar <- do.call(rbind, lapply(1:n, function(j) { s0 <- st[j]; e <- en[j]; dd <- sign(e - s0); b <- e - dd * min(hd, abs(e - s0) * .6)
      data.frame(g = c(rep(paste0("b", j), 4), rep(paste0("h", j), 3)), col = cols[j],
                 x = c(j + 1 - aw, j + 1 + aw, j + 1 + aw, j + 1 - aw, j + 1 - hw, j + 1 + hw, j + 1), y = c(s0, s0, b, b, b, b, e)) }))
    fmt <- function(v) formatC(abs(v), format = "f", digits = dig)
    tx <- data.frame(x = 2:(n + 1), y = ifelse(d <= 0, pmin(st, en) - 3, pmax(st, en) + 3), v = d,
                     lab = ifelse(d <= 0, paste0(fmt(d), " pts narrowed"), paste0(fmt(d), " pts widened")))
    bars <- data.frame(x = c(1, n + 2), y = c(100, endv), col = c(GRAY, end_col), lab = c("100", formatC(endv, format = "f", digits = dig)))
    ggplot() + geom_hline(yintercept = 0, colour = "#8a8f99") +
      geom_col(data = bars, aes(x, y, fill = col), width = .62) +
      geom_text(data = bars, aes(x, y + 3, label = lab), vjust = 0, family = KFONT, size = 5.6, fontface = "bold", colour = INK) +
      annotate("text", x = n + 2, y = endv / 2, label = paste0(end_note, "\n", formatC(100 - endv, format = "f", digits = dig), " pts\nnarrowed"), family = KFONT, size = note_size, fontface = "bold", colour = "white", lineheight = .95) +
      geom_polygon(data = ar, aes(x, y, group = g, fill = col)) +
      geom_segment(data = data.frame(x = 1:(n + 1), y = c(100, en)), aes(x = x + .36, xend = x + 1 - .36, y = y, yend = y), linetype = "dotted", colour = "#8a8f99") +
      geom_text(data = tx, aes(x, y, label = lab, vjust = ifelse(v <= 0, 1, 0)), family = KFONT, size = 4.3, fontface = "bold", colour = ifelse(tx$v <= 0, "#b9471a", "#5b606a")) +
      scale_fill_identity() +
      scale_x_continuous(breaks = 1:(n + 2), labels = k) + scale_y_continuous(limits = c(0, 112), breaks = c(0, 50, 100)) +
      labs(x = NULL, y = ylab) + thm() +
      theme(panel.grid.major.x = element_blank(), panel.grid.major.y = element_line(colour = "#eceef1"), axis.text.x = element_text(size = 12, colour = INK, lineheight = .95),
            axis.title.y = element_text(size = 12, colour = "#5b606a"))
  }
  SEP <- SEP3
  list(
  # ---- 한눈에 1: 감정 차이 지수 (2006–10 = 100) -------------------------------
  g0_gap = function() {
    d0 <- SC_SUM[["dist_2006_10"]]; d1 <- SC_SUM[["dist_2021_25"]]
    g <- data.frame(p = factor(c("2006–10", "2021–25"), c("2021–25", "2006–10")), v = c(100, 100 * d1 / d0))
    p <- ggplot(g, aes(v, p)) + geom_col(width = .55, fill = c(GRAY, INK)) +
      geom_text(aes(label = sprintf("%.0f", v)), hjust = -0.25, family = KFONT, size = 5.5, fontface = "bold") +
      annotate("segment", x = 100, xend = 100 * d1 / d0 + 2, y = 1.62, yend = 1.62, arrow = arrow(length = unit(.18, "cm")), colour = ORG, linewidth = .9) +
      annotate("text", x = 75, y = 1.62, label = sprintf("%.0f pts narrower", 100 * (1 - d1 / d0)), family = KFONT, size = 4.6, colour = ORG, fontface = "bold", vjust = 1.6) +
      scale_x_continuous(limits = c(0, 118), breaks = c(0, 50, 100)) + labs(x = "Emotion gap between K-pop and pop songs (2006–10 = 100)", y = NULL) + thm()
    p
  },
  # ---- 한눈에 2: 100에서 47까지, 네 가지 변화가 각각 몇 점씩 줄였나 ----------------
  g0_parts = function() {
    d <- -PT(SC$parts$pct)
    wf(c("④ Scene mix\nchanged", "⑤ More English\nwithin scenes", "Emotions of\nKorean lyrics\nchanged", "Emotions of\nEnglish lyrics\nchanged"), d,
       c(ORG, BLU, "#e9b28f", "#9cc1ec"), "2021–25", INK)
  },
  # ---- ④-1 사실: 장면별 노래 비중 2006–10 → 2021–25 ----------------------------
  g4_1_share = function() {
    s <- S; s$d <- s$W1 - s$W0; s <- s[order(s$d), ]; s$scene <- factor(s$scene, rev(s$scene))
    s$col <- ifelse(s$d < 0, INK, ORG); s$hl <- s$scene %in% SEP
    ys <- which(levels(s$scene) %in% SEP)
    p <- ggplot(s, aes(y = scene)) + geom_blank(aes(x = W0 * 100)) +
      annotate("rect", xmin = -Inf, xmax = Inf, ymin = min(ys) - .5, ymax = max(ys) + .5, fill = "#fbe9df") +
      geom_segment(aes(x = W0 * 100, xend = W1 * 100, yend = scene, colour = col), linewidth = 1.3, arrow = arrow(length = unit(.17, "cm"), type = "closed")) +
      geom_point(aes(W0 * 100), colour = "#9aa0aa", size = 3) +
      geom_text(aes(x = pmax(W0, W1) * 100 + 1, label = sprintf("%.0f → %.0f", W0 * 100, W1 * 100)), hjust = 0, family = KFONT, size = 3.8) +
      scale_colour_identity() + scale_x_continuous(limits = c(0, 41), breaks = c(0, 10, 20, 30)) +
      annotate("text", x = 40.5, y = mean(ys), label = "3 breakup-related scenes\ntotal 47 → 19", hjust = 1, vjust = .5, family = KFONT, size = 3.9, fontface = "bold", colour = "#c4511a", lineheight = .95) +
      labs(x = "Scene weight: out of 100 K-pop emotion words,\nhow many came from songs of this scene", y = NULL) + scale_y_discrete(labels = sc2) + thm() + SCY
    p
  },
  # ---- ④-2 이유: 장면마다 팝송과의 감정 차이 (두 구간 평균, 제곱합, 2006–10 K-pop = 100) ---- proto/dist2.py 결과
  g4_2_dist = function() {
    ds <- sc_read("v8_scene_dist_two_periods.csv"); d0 <- SC_SUM[["dist_2006_10"]]
    ds$idx <- ds$dist / d0 * 100; ds <- ds[order(ds$idx), ]; ds$scene <- factor(ds$scene, ds$scene)
    p <- ggplot(ds, aes(idx, scene)) +
      geom_col(aes(fill = ifelse(W1 < W0, "Scenes that shrank 2006–10 → 2021–25", "Scenes that grew 2006–10 → 2021–25")), width = .62) +
      geom_text(aes(x = idx + 5, label = sprintf("%.0f", idx)), hjust = 0, family = KFONT, size = 4.4, fontface = "bold", colour = INK) +
      scale_fill_manual(values = c("Scenes that shrank 2006–10 → 2021–25" = INK, "Scenes that grew 2006–10 → 2021–25" = ORG), name = NULL,
                        breaks = c("Scenes that shrank 2006–10 → 2021–25", "Scenes that grew 2006–10 → 2021–25")) +
      scale_x_continuous(limits = c(0, 330), breaks = c(0, 100, 200, 300)) + scale_y_discrete(labels = sc2, expand = expansion(add = c(.6, .6))) +
      labs(x = "Emotion gap with pop songs\n(0 = same as pop, 100 = how different all K-pop in 2006–10 was from pop)", y = NULL) + thm() + SCY + theme(legend.position = "top")
    p
  },
  # ---- ④-2b 짝: 이별 관련 3개 장면 → 그리움·슬픔·비탄 (두 구간 평균, 감정 단어 기준) ---- proto/pair.py 결과
  g4_2b_pair = function() {
    pe <- sc_read("v8_scene_pair_emotions.csv")
    pe$group <- ifelse(pe$group == "K-pop 전체", "All K-pop", ifelse(pe$group == "팝송", "Pop songs", pe$group))
    GR <- c("이별 후 회상", "이별의 아픔", "헤어짐", "All K-pop", "Pop songs"); PAIR <- c(Brooding = "이별 후 회상", Sad = "이별의 아픔", Mournful = "헤어짐")
    pe$group <- factor(pe$group, rev(GR)); pe$emotion <- factor(pe$emotion, names(PAIR))
    pe$k <- ifelse(pe$group == "Pop songs", "팝송", ifelse(pe$group == "All K-pop", "K-pop 전체", ifelse(PAIR[as.character(pe$emotion)] == pe$group, "짝", "다른 이별 장면")))
    p <- ggplot(pe, aes(pct, group, fill = k)) + geom_col(width = .66) +
      geom_text(aes(x = pct + 1, label = sprintf("%.1f%%", pct), fontface = ifelse(k == "짝", "bold", "plain")), hjust = 0, family = KFONT, size = 3.8) +
      facet_wrap(~emotion, nrow = 1) +
      scale_fill_manual(values = c(짝 = ORG, `다른 이별 장면` = "#f3c6ad", `K-pop 전체` = GRAY, 팝송 = BLU), guide = "none") +
      scale_x_continuous(limits = c(0, 44), breaks = c(0, 10, 20, 30), labels = function(x) paste0(x, "%"), expand = c(0, 0)) +
      labs(x = "Share of this emotion among those songs' emotion words", y = NULL) + scale_y_discrete(labels = sc2) + thm() + SCY +
      theme(strip.text = element_text(size = 14, face = "bold", colour = INK), panel.spacing = unit(1.2, "lines"))
    p
  },
  # ---- ④-3 크기: 장면 구성 변화의 기여 (폭포 그래프) ----------------------------
  g4_3_waterfall = function() {
    cm <- setNames(S$comp, S$scene)
    v <- c(sum(cm[SEP]), cm[["자연·풍경"]], cm[["밤 감성"]] + cm[["감정 고백"]])
    v <- c(v, SC$parts$pct[1] - sum(v))   # 나머지 장면 + 대표 장면 없는 곡
    d <- -PT(v)
    wf(c("3 breakup\nscenes shrank", "Nature & Scenery\n(자연·풍경)\ngrew", "Night Mood ·\nConfession grew\n(밤 감성·감정 고백)", "Other scenes"), d,
       ifelse(d <= 0, ORG, "#8a8f99"), "Gap with only\nscene mix changes", "#4f6585", dig = 1, end_note = "Scene mix:", note_size = 3.7)
  },
  # ---- ④-4 확인: 이별 장면 - 노래 수가 줄어든 몫 vs 같은 장면 안 변화 -----------------
  g4_4_count_vs_within = function() {
    e3 <- SC$scenes[SC$scenes$scene %in% SEP, ]; e3$other <- PT(e3$mix + e3$ko + e3$en); e3$comp <- PT(e3$comp)
    dd <- rbind(data.frame(scene = e3$scene, v = e3$comp, k = "Scene weight shrank"), data.frame(scene = e3$scene, v = e3$other, k = "Emotions·English changed within the scene"))
    dd <- rbind(dd, data.frame(scene = "3 scenes combined", v = c(sum(e3$comp), sum(e3$other)), k = c("Scene weight shrank", "Emotions·English changed within the scene")))
    dd$scene <- factor(dd$scene, rev(c("3 scenes combined", SEP))); dd$k <- factor(dd$k, c("Scene weight shrank", "Emotions·English changed within the scene"))
    p <- ggplot(dd, aes(v, scene, fill = k)) + geom_col(position = position_dodge2(.72, reverse = TRUE), width = .66) +
      geom_text(aes(label = sprintf("%.1f pts", v), x = v + .5, group = k), position = position_dodge2(.66, reverse = TRUE), hjust = 0, family = KFONT, size = 4, fontface = "bold") +
      scale_fill_manual(values = c(ORG, GRAY), name = NULL) + scale_x_continuous(limits = c(0, 44)) +
      labs(x = "Points of gap with pop narrowed (2006–10 = 100)", y = NULL) + scale_y_discrete(labels = sc2) + thm() + SCY + theme(legend.position = "top") + guides(fill = guide_legend(reverse = FALSE))
    p
  },
  # ---- ④ 토글: 슬픔 비율 변화 나누기 ------------------------------------------
  g4_t_sad = function() {
    sp <- sc_read("v8_emo_split_pooled.csv"); sp <- sp[sp$emotion == "Sad", ]
    q <- data.frame(k = factor(c("Scene mix changed", "Less sad\nwithin the same scene", "Total"), c("Scene mix changed", "Less sad\nwithin the same scene", "Total")),
                    v = c(sp$comp, sp$within, sp$comp + sp$within))
    p <- ggplot(q, aes(k, v, fill = k)) + geom_hline(yintercept = 0, colour = "#8a8f99") + geom_col(width = .55) +
      geom_text(aes(label = sprintf("−%.1f%%p", abs(v))), vjust = 1.5, family = KFONT, size = 4.4, fontface = "bold", colour = INK) + scale_y_continuous(labels = function(x) paste0(x, "%p"), limits = c(-6.2, 0)) +
      scale_fill_manual(values = c(ORG, GRAY, INK), guide = "none") +
      labs(x = NULL, y = "Change in Sad share", subtitle = sprintf("Sad among K-pop emotion words %.1f%% → %.1f%% (emotion-word basis)", sp$p0, sp$p1)) + thm() + theme(panel.grid.major.x = element_blank())
    p
  },
  # ---- ⑤-1 장면 안 영어 비율 --------------------------------------------------
  g5_1_eng = function() {
    s <- S; s <- s[order(s$en1 - s$en0), ]; s$scene <- factor(s$scene, s$scene); s$top <- rank(-(s$en1 - s$en0)) <= 3
    p <- ggplot(s, aes(y = scene)) +
      geom_segment(aes(x = en0 * 100, xend = en1 * 100, yend = scene, colour = top), linewidth = 1.3, arrow = arrow(length = unit(.17, "cm"), type = "closed")) +
      geom_point(aes(en0 * 100), colour = "#9aa0aa", size = 3) +
      geom_text(aes(x = pmax(en0, en1) * 100 + 1.2, label = sprintf("%.0f%% → %.0f%%", en0 * 100, en1 * 100), fontface = ifelse(top, "bold", "plain")), hjust = 0, family = KFONT, size = 3.8) +
      scale_colour_manual(values = c(`TRUE` = BLU, `FALSE` = "#aab0ba"), guide = "none") + scale_x_continuous(limits = c(0, 72), labels = function(x) paste0(x, "%")) +
      labs(x = "English share of the emotion words in that scene's songs", y = NULL) + scale_y_discrete(labels = sc2) + thm() + SCY
    p
  },
  # ---- ⑤-2 그 영어 증가의 기여, 장면별 -----------------------------------------
  g5_2_mix = function() {
    m <- SC$scenes; m$mix <- PT(m$mix); m$lab <- ifelse(m$scene == "기타", "No dominant scene", m$scene); m <- m[order(m$mix), ]; m$lab <- factor(m$lab, m$lab)
    p <- ggplot(m, aes(mix, lab, fill = ifelse(scene %in% c("끌림·설렘의 순간", "자기 주장·당당함"), "a", ifelse(mix >= 0, "b", "c")))) +
      geom_vline(xintercept = 0, colour = "#8a8f99") + geom_col(width = .62) +
      geom_text(aes(x = ifelse(mix >= 0, mix + .1, mix - .1), label = sub("-", "−", sprintf("%.1f pts", mix)), hjust = ifelse(mix >= 0, 0, 1)), family = KFONT, size = 3.8) +
      scale_fill_manual(values = c(a = BLU, b = "#9cc1ec", c = GRAY), guide = "none") +
      scale_x_continuous(limits = c(-1.4, 5.6)) +
      dir_axis(-1.4, 5.6, nrow(m) + .85) + scale_y_discrete(labels = sc2, expand = expansion(add = c(.6, 1.1))) + SCY +
      labs(x = sprintf("Points of gap with pop narrowed (sum = %.1f pts)", PT(SC$parts$pct[2])), y = NULL) + thm()
    p
  },
  # ---- ⑤-3a(접기) 당당함 장면 비중, 모든 연도 (④-1과 같은 감정 단어 기준, proto/sa3.py 결과)
  g5_3a_trend = function() {
    a <- sc_read("v8_sa_year_word.csv"); am <- sc_read("v8_sa_per_word.csv"); am$x <- c(2008, 2013, 2018, 2023)
    p <- ggplot() + geom_col(data = am, aes(x, word), width = 4.2, fill = "#f6c3a6") +
      geom_text(data = am, aes(x, word, label = sprintf("%.1f%%", word)), vjust = -0.6, family = KFONT, size = 4.6, fontface = "bold", colour = "#c4511a") +
      geom_point(data = a, aes(year, word), colour = "#8a8f99", size = 1.8) +
      scale_x_continuous(breaks = am$x, labels = am$per) + scale_y_continuous(labels = function(x) paste0(x, "%"), limits = c(0, 25)) +
      labs(x = NULL, y = "Self-Assertion (당당함) scene weight\n(emotion-word basis)") + thm() + theme(panel.grid.major.x = element_blank())
    p
  },
  # ---- ⑤-3b/c 당당함 노래의 신남·자신감: 2006–10 vs 2021–25 (다른 탭과 같은 두 구간, proto/sa_two_periods.csv = sa2.py 결과)
  g5_3b_compare = function() {
    T2 <- sc_read("v8_sa_two_periods.csv"); T2 <- T2[T2$period != "2011–20", ]
    bb <- SC_SUM[["popular_selfassert_bb"]] * 100
    b <- rbind(data.frame(per = T2$period, v = T2$sum_sc * 100, k = "Self-Assertion (당당함) songs"), data.frame(per = T2$period, v = T2$other * 100, k = "Other K-pop songs"))
    b$k <- factor(b$k, c("Self-Assertion (당당함) songs", "Other K-pop songs"))
    p <- ggplot(b, aes(per, v, fill = k)) + geom_col(position = position_dodge(.7), width = .62) +
      geom_text(aes(label = sprintf("%.1f%%", v)), position = position_dodge(.7), vjust = -0.5, family = KFONT, size = 4) +
      scale_fill_manual(values = c(ORG, GRAY), name = NULL) + scale_y_continuous(labels = function(x) paste0(x, "%"), limits = c(0, 21)) +
      scale_x_discrete(labels = sprintf("%s\n(Self-Assertion: %d songs)", T2$period, T2$n)) +
      labs(x = NULL, y = "Gleeful·Confident share\nof emotion words") + thm() + theme(panel.grid.major.x = element_blank())
    p
  },
  # ---- ⑤-3b/c 당당함 노래의 신남·자신감: 2006–10 vs 2021–25 (다른 탭과 같은 두 구간, proto/sa_two_periods.csv = sa2.py 결과)
  g5_3c_lang = function() {
    T2 <- sc_read("v8_sa_two_periods.csv"); T2 <- T2[T2$period != "2011–20", ]
    bb <- SC_SUM[["popular_selfassert_bb"]] * 100
    b <- rbind(data.frame(per = T2$period, v = T2$sum_sc * 100, k = "Self-Assertion (당당함) songs"), data.frame(per = T2$period, v = T2$other * 100, k = "Other K-pop songs"))
    b$k <- factor(b$k, c("Self-Assertion (당당함) songs", "Other K-pop songs"))
    p <- ggplot(b, aes(per, v, fill = k)) + geom_col(position = position_dodge(.7), width = .62) +
      geom_text(aes(label = sprintf("%.1f%%", v)), position = position_dodge(.7), vjust = -0.5, family = KFONT, size = 4) +
      scale_fill_manual(values = c(ORG, GRAY), name = NULL) + scale_y_continuous(labels = function(x) paste0(x, "%"), limits = c(0, 21)) +
      scale_x_discrete(labels = sprintf("%s\n(Self-Assertion: %d songs)", T2$period, T2$n)) +
      labs(x = NULL, y = "Gleeful·Confident share\nof emotion words") + thm() + theme(panel.grid.major.x = element_blank())
    c2 <- rbind(data.frame(per = T2$period, v = T2$ko * 100, k = "In Korean words"), data.frame(per = T2$period, v = T2$en * 100, k = "In English words"))
    c2$k <- factor(c2$k, c("In Korean words", "In English words")); c2$x <- as.numeric(factor(c2$per))
    p <- ggplot(c2, aes(x, v, colour = k)) + geom_line(linewidth = 1.4) + geom_point(size = 3.6) +
      geom_text(aes(label = sprintf("%s %.1f%%", ifelse(x == 1, "", ""), v), hjust = ifelse(x == 1, 1.25, -0.25)), family = KFONT, size = 4.2, fontface = "bold", show.legend = FALSE) +
      scale_colour_manual(values = c(ORG, BLU), name = NULL) + scale_x_continuous(breaks = 1:2, labels = T2$period, expand = expansion(.35)) +
      scale_y_continuous(labels = function(x) paste0(x, "%"), limits = c(0, 14)) +
      labs(x = NULL, y = "Gleeful·Confident share\nof emotion words") + thm() + theme(panel.grid.major.x = element_blank())
    p
  },
  # ---- ⑥-1 몽환 비율 ---------------------------------------------------------
  g6_1_dreamy = function() {
    mo <- SC$emo[SC$emo$emotion == "Dreamy", ]
    g6 <- data.frame(g = factor(c("K-pop 2006–10", "K-pop 2021–25", "Pop songs (20-yr avg)"), c("K-pop 2006–10", "K-pop 2021–25", "Pop songs (20-yr avg)")), v = c(mo$k0, mo$k1, mo$bb) * 100)
    p <- ggplot(g6, aes(g, v, fill = g)) + geom_col(width = .55) + geom_text(aes(label = sprintf("%.1f%%", v)), vjust = -0.5, family = KFONT, size = 5.4, fontface = "bold") +
      scale_fill_manual(values = c(GRAY, NAT, BLU), guide = "none") + scale_y_continuous(labels = function(x) paste0(x, "%"), limits = c(0, 8.2)) +
      labs(x = NULL, y = "Dreamy share of emotion words") + thm() + theme(panel.grid.major.x = element_blank(), axis.text.x = element_text(size = 13, colour = INK))
    p
  },
  # ---- ⑥-2 몽환이 늘어 멀어진 기여, 장면별 --------------------------------------
  g6_2_dreamy_scene = function() {
    dr <- SC$dreamy[abs(SC$dreamy$pct) >= .5, ]; dr$pct <- PT(dr$pct); dr$lab <- ifelse(dr$scene == "기타", "No dominant scene", dr$scene); dr <- dr[order(-dr$pct), ]; dr$lab <- factor(dr$lab, dr$lab)
    p <- ggplot(dr, aes(pct, lab, fill = scene == "자연·풍경")) + geom_vline(xintercept = 0, colour = "#8a8f99") + geom_col(width = .6) +
      geom_text(aes(x = ifelse(pct >= 0, pct + .08, pct - .08), label = sub("-", "−", sprintf("%.1f pts", pct)), hjust = ifelse(pct >= 0, 0, 1)), family = KFONT, size = 3.9) +
      scale_fill_manual(values = c(`TRUE` = NAT, `FALSE` = GRAY), guide = "none") + scale_x_continuous(limits = c(-4.2, 1.2)) +
      dir_axis(-4.2, 1.2, nrow(dr) + .85) + scale_y_discrete(labels = sc2, expand = expansion(add = c(.6, 1.1))) + SCY + labs(x = sub("-", "−", sprintf("Points of gap with pop narrowed (negative = widened; Dreamy total %.1f pts)", PT(SC$emo$pct[SC$emo$emotion == "Dreamy"]))), y = NULL) + thm()
    p
  },
  # ---- 부록 2a 네 구간: 팝송과의 감정 차이 (2006–10 = 100) ---- proto/unify.py 결과
  ga2_chain_dist = function() {
    cd <- data.frame(per = c("2006–10", "2011–15", "2016–20", "2021–25"), v = c(0.0237, 0.0153, 0.0190, 0.0111) / 0.0237 * 100)
    cd$x <- 1:4; cd$end <- cd$x %in% c(1, 4)
    p <- ggplot(cd, aes(x, v)) + geom_line(colour = "#9aa0aa", linewidth = 1.1) +
      annotate("segment", x = 1, xend = 4, y = 100, yend = cd$v[4], colour = ORG, linewidth = 1, linetype = "22") +
      geom_point(aes(colour = end), size = 4.2) + scale_colour_manual(values = c(`TRUE` = INK, `FALSE` = "#9aa0aa"), guide = "none") +
      geom_text(aes(label = sprintf("%.0f", v)), vjust = -1.1, family = KFONT, size = 4.8, fontface = "bold") +
      annotate("text", x = 2.5, y = 58, label = "Drifted apart again midway", family = KFONT, size = 3.9, colour = "#5b606a") +
      annotate("text", x = 3.45, y = 106, label = "Orange dashes = main text ④–⑥: first vs last only", family = KFONT, size = 3.9, colour = ORG, fontface = "bold") +
      scale_x_continuous(breaks = 1:4, labels = cd$per, expand = expansion(add = .35)) + scale_y_continuous(limits = c(0, 118), breaks = c(0, 50, 100)) +
      labs(x = NULL, y = "Emotion gap with pop songs\n(2006–10 = 100)") + thm() + theme(panel.grid.major.x = element_blank(), axis.text.x = element_text(size = 13, colour = INK))
    p
  },
  # ---- 부록 2b 네 요인: 처음과 끝 비교 vs 네 구간 이어 붙이기 ----
  ga2_chain_parts = function() {
    cp <- sc_read("v8_chain_parts.csv"); names(cp)[1] <- "part"
    cp$part <- c("Scene mix", "English share\nwithin scenes", "Emotions of\nKorean lyrics", "Emotions of\nEnglish lyrics")
    pp <- rbind(data.frame(part = cp$part, v = PT(cp[["두 끝"]]), k = "First vs last only (main text)"), data.frame(part = cp$part, v = PT(cp[["네 구간 이어 붙이기"]]), k = "Chaining four 5-year periods"))
    pp$part <- factor(pp$part, rev(cp$part)); pp$k <- factor(pp$k, c("First vs last only (main text)", "Chaining four 5-year periods"))
    p <- ggplot(pp, aes(v, part, fill = k)) + geom_col(position = position_dodge2(.72, reverse = TRUE), width = .7) +
      geom_text(aes(label = sprintf("%.0f pts", v), x = v + .5, group = k), position = position_dodge2(.7, reverse = TRUE), hjust = 0, family = KFONT, size = 4, fontface = "bold") +
      scale_fill_manual(values = c(INK, ORG), name = NULL) + scale_x_continuous(limits = c(0, 25)) +
      labs(x = "Points of gap with pop narrowed (2006–10 = 100)", y = NULL) + thm() + theme(legend.position = "top")
    p
  },
  # ---- 부록 3 다른 이유 점검: 그룹 구성을 2006–10년 그대로 두었다면 ---- proto/apx.py 결과
  ga3_checks = function() {
    ck <- sc_read("v8_apx_checks.csv")
    ck$scene <- ifelse(ck$scene == "자기 주장·당당함", "당당함", ck$scene)
    ck$scene <- factor(ck$scene, rev(c("이별 3개 장면", "이별의 아픔", "헤어짐", "이별 후 회상", "자연·풍경", "당당함")))
    ck$check <- factor(ifelse(ck$check == "장르", "Genre mix held fixed", "English share·lyric length\nmix held fixed"), c("Genre mix held fixed", "English share·lyric length\nmix held fixed"))
    p <- ggplot(ck, aes(y = scene)) +
      geom_segment(aes(x = p0, xend = p1, yend = scene), colour = INK, linewidth = 1.1, arrow = arrow(length = unit(.16, "cm"), type = "closed")) +
      geom_point(aes(x = p0), colour = "#9aa0aa", size = 3) +
      geom_point(aes(x = p1_fixed), shape = 21, colour = ORG, fill = NA, stroke = 1.8, size = 4.6) +
      facet_wrap(~check, nrow = 1) +
      scale_x_continuous(limits = c(0, 50), breaks = c(0, 10, 20, 30, 40), labels = function(x) paste0(x, "%")) +
      labs(x = "Scene weight (emotion-word basis)", y = NULL) + scale_y_discrete(labels = sc2) + thm() + SCY +
      theme(strip.text = element_text(size = 13.5, face = "bold", colour = INK), panel.spacing = unit(1.4, "lines"))
    p
  },
  # ---- 부록 2c 장면별 합계: 처음과 끝 vs 네 구간 이어 붙이기 ----
  ga2_chain_scenes = function() {
    cs <- sc_read("v8_chain_scenes.csv")
    cs$lab <- ifelse(cs$scene == "기타", "No dominant scene", ifelse(cs$scene == "자기 주장·당당함", "당당함", cs$scene))
    e3 <- cs$scene %in% SEP
    cs[["두 끝 합계"]] <- PT(cs[["두 끝 합계"]]); cs[["이어 붙인 합계"]] <- PT(cs[["이어 붙인 합계"]])
    cs <- rbind(data.frame(lab = "3 breakup scenes combined", a = sum(cs[e3, "두 끝 합계"]), b = sum(cs[e3, "이어 붙인 합계"])),
                data.frame(lab = cs$lab, a = cs[["두 끝 합계"]], b = cs[["이어 붙인 합계"]]))
    cs <- cs[c(1, order(-cs$a[-1]) + 1), ]; lv <- rev(cs$lab)
    cl <- rbind(data.frame(lab = cs$lab, v = cs$a, k = "First vs last only (main text)"), data.frame(lab = cs$lab, v = cs$b, k = "Chaining four 5-year periods"))
    cl$lab <- factor(cl$lab, lv); cl$k <- factor(cl$k, c("First vs last only (main text)", "Chaining four 5-year periods"))
    yb <- which(lv == "3 breakup scenes combined")
    p <- ggplot(cl, aes(v, lab, fill = k)) + geom_blank() +
      annotate("rect", xmin = -Inf, xmax = Inf, ymin = yb - .5, ymax = yb + .5, fill = "#fbe9df") +
      geom_vline(xintercept = 0, colour = "#8a8f99") + geom_col(position = position_dodge2(.72, reverse = TRUE), width = .72) +
      geom_text(aes(label = sub("-", "−", sprintf("%.0f pts", v)), x = ifelse(v >= 0, v + .6, v - .6), hjust = ifelse(v >= 0, 0, 1), group = k),
                position = position_dodge2(.72, reverse = TRUE), family = KFONT, size = 3.5) +
      scale_fill_manual(values = c(INK, ORG), name = NULL) + scale_x_continuous(limits = c(-13.5, 54)) +
      labs(x = "Points of gap with pop narrowed\n(sum of four factors per scene; negative = widened)", y = NULL) + scale_y_discrete(labels = sc2) + thm() + SCY + theme(legend.position = "top")
    p
  }
  )
})
V8_H <- c(g0_gap = 2.6, g0_parts = 4.4, g4_1_share = 6.1, g4_2_dist = 5.8, g4_2b_pair = 4.0, g4_3_waterfall = 4.9, g4_4_count_vs_within = 4.2, g4_t_sad = 3.6, g5_1_eng = 5.8, g5_2_mix = 5.6, g5_3a_trend = 3.8, g5_3b_compare = 3.8, g5_3c_lang = 3.6, g6_1_dreamy = 3.6, g6_2_dreamy_scene = 4.8, ga2_chain_dist = 3.6, ga2_chain_parts = 4.0, ga3_checks = 4.8, ga2_chain_scenes = 7.0)
