# =====================================================================
#  scene.R : 장면 분석(신유진) 결과 읽기 · 그래프 · 추천 카드
#  - scene_data/ 폴더의 CSV만 읽습니다 (가사 원문 없음, 분석은 Python으로 미리 계산)
#  - 그래프는 R/scene_v8_plots.R(V8), 화면은 R/scene_v8_ui.R(sc_ui_<탭>)에 있습니다.
# =====================================================================
suppressPackageStartupMessages({ library(shiny); library(ggplot2) })

# ---- 데이터 읽기 (파일이 없으면 바로 멈춤) ---------------------------------
SC_DIR <- file.path("pre_final_final", "scene_data")   # merged app: path from the app folder
SC_FILES <- c(parts = "scene_route_parts.csv", scenes = "scene_route_scenes.csv", emo = "scene_emo_route.csv",
              split = "scene_emo_split.csv", dist = "scene_dist.csv", genre = "scene_genre.csv",
              checks = "scene_checks.csv", sa_share = "scene_selfassert_share.csv", sa_lang = "scene_selfassert_lang.csv",
              sa_words = "scene_selfassert_words.csv", dreamy = "scene_dreamy_by_scene.csv", lift = "scene_emotion_lift.csv",
              songs = "scene_rec_songs.csv", summary = "scene_summary.csv", cats = "scene_categories.csv")
sc_missing <- SC_FILES[!file.exists(file.path(SC_DIR, SC_FILES))]
if (length(sc_missing))
  stop("Scene analysis files are missing: ", paste(file.path(SC_DIR, sc_missing), collapse = ", "),
       "\n  The scene_data/ folder must be in the same folder as app.R.", call. = FALSE)
# 감정 이름만 영어로 바꿔 읽습니다 (장면 이름 · 가사 단어는 한국어 그대로)
sc_read <- function(f, ...) emo_en(read.csv(file.path(SC_DIR, f), fileEncoding = "UTF-8", check.names = FALSE, stringsAsFactors = FALSE, ...))
SC <- lapply(SC_FILES, sc_read)
SC_SUM <- setNames(SC$summary$value, SC$summary$key)
SC_EMO <- setdiff(names(SC$songs), c("title", "artist", "year", "eng_pct", "scene", "emo_words"))   # 18개 감정 (영어 이름)
SC_SCENES <- SC$lift$scene                                                                     # 추천에 쓰는 10개 장면 (한국어 이름)

# 화면에 보일 이름 (감정은 이미 영어)
sc_short <- function(x) emo_en(x)
sc_name  <- function(x) emo_en(x)

# ---- 색 (HTML 페이지와 같은 색) --------------------------------------------
SCOL <- c(ink = "#17181c", sub = "#8a8f99", grid = "#eceef1", en = "#2370cd", ko = "#e0662a",
          nat = "#7a4fc4", hi = "#c0306b", lo = "#4f6585")
SEP3 <- c("이별의 아픔", "헤어짐", "이별 후 회상")   # 이별 관련 3개 장면

sc_theme <- function(base = 14) theme_app(base) + theme(panel.grid.major.y = element_blank(), axis.text = element_text(size = 12), plot.margin = margin(6, 14, 6, 6))
pct_lab <- function(v, d = 0) paste0(formatC(v, format = "f", digits = d), "%")
sgn <- function(v, d = 1) paste0(ifelse(v > 0, "+", ifelse(v < 0, "−", "")), formatC(abs(v), format = "f", digits = d))

# 과정 ④–⑥·들어가기·부록 그래프는 R/scene_v8_plots.R (V8 목록)에 있습니다.

# =====================================================================
#  1번 탭: 장면 분석 전처리, 장면 카테고리 표 (지금 화면에서는 R/ui_parts.R의 카드를 씁니다)
# =====================================================================
sc_prep_ui <- function() tagList(
  p(HTML("We used the same Melon K-pop songs as the emotion analysis, but found the scenes a song depicts from <b>all Korean words in the lyrics</b> rather than emotion words. Only a song × word frequency table was used, not the original lyric text.")),
  tags$ol(lapply(SC_STEPS, function(s) tags$li(HTML(sprintf("<b>%s: </b>%s", s[1], s[2]))))))

sc_category_table <- function() {
  k <- SC$cats
  data.frame(Scene = scn_en(sub("^\\(삭제\\) ", "", k$scene_name)), Definition = ifelse(is.na(SCN_DEF_EN[k$scene_id]), k$definition, SCN_DEF_EN[k$scene_id]),
             `Top 10 words` = k$top10_words,
             `Songs with this dominant scene` = sprintf("%d songs (%.1f%%)", k$n_songs_dominant, k$pct_songs_dominant),
             Analysis = ifelse(k$use_in_analysis == "사용", "Used", "Excluded"), check.names = FALSE)
}

# =====================================================================
#  추천 카드 (멜론 모바일 차트처럼 한 곡씩 네모 상자)
# =====================================================================
# 감정 → 카드 왼쪽 네모 색 (사랑 / 슬픔·이별 / 신남·자신감 / 밝음 / 몽환 / 거침)
SC_EMO_GROUP <- emo_en(c("로맨틱" = "hi", "슬픔" = "lo", "비탄·이별" = "lo", "생각에 잠김·그리움" = "lo", "우울" = "lo", "비관" = "lo", "불안" = "lo",
                  "신남" = "ko", "흥분" = "ko", "자신감" = "ko", "쾌활" = "ko", "행복" = "en", "희망" = "en", "진심" = "en", "평온" = "en",
                  "몽환" = "nat", "분노" = "ink", "공격적" = "ink"))
youtube_url <- function(artist, title) paste0("https://www.youtube.com/results?search_query=", utils::URLencode(paste(artist, title), reserved = TRUE))

rec_card <- function(rank, title, artist, tile, tile_emo, chips, why = NULL, note = NULL) {
  grp <- unname(SC_EMO_GROUP[tile_emo]); if (is.na(grp)) grp <- "ink"; col <- SCOL[[grp]]
  div(class = "mcard",
      div(class = "mrank", rank),
      div(class = "mtile", style = sprintf("background:%s", col), span(tile)),
      div(class = "minfo",
          div(class = "mtitle", title), div(class = "martist", artist),
          div(class = "mchips", lapply(chips, function(x) span(class = "mchip", HTML(x)))),
          if (!is.null(why)) div(class = "mwhy", HTML(why)),
          if (!is.null(note)) div(class = "mnote", note)),
      tags$a(class = "myt", href = youtube_url(artist, title), target = "_blank", rel = "noopener",
             title = paste("Search YouTube for", title), HTML("<span class='play'>&#9654;</span><span>YouTube</span>")))
}

# 기능 1: 장면 + 감정 + 영어 비중 → TOP 5
sc_recommend <- function(scene, emo, eng = c(0, 100)) {
  s <- SC$songs; all <- s[s$scene == scene, ]
  pool <- all[all$eng_pct >= eng[1] & all$eng_pct <= eng[2], ]
  top <- pool[order(-pool[[emo]], -pool$emo_words), ][seq_len(min(5, nrow(pool))), ]
  list(top = top, n_all = nrow(all), n_pool = nrow(pool), mean_all = mean(all[[emo]]), mean_kpop = mean(s[[emo]]))
}

# =====================================================================
#  추천 기능 1 시각화와 부록 (v8)
# =====================================================================
# 장면 × 감정 180개 조합마다 TOP 5가 그 감정을 평균 몇 % 담는지 (영어 비중 거르지 않음). 앱 시작 때 한 번 계산
SC_FIT <- do.call(rbind, lapply(SC_SCENES, function(sc) do.call(rbind, lapply(SC_EMO, function(e) {
  t <- sc_recommend(sc, e)$top; data.frame(scene = sc, emo = e, top5 = mean(t[[e]]) * 100, smean = mean(SC$songs[SC$songs$scene == sc, e]) * 100) }))))
sc_fit_level <- function(v) ifelse(v >= 20, "강함", ifelse(v >= 10, "보통", "약함"))

# 기능 1 감정 칩 이름: 감정 + 작은 색 점 (고른 장면에서 TOP 5가 그 감정을 얼마나 진하게 담는지: 진한 주황 강함 / 연한 주황 보통 / 회색 약함)
sc_emo_names <- function(scene) {
  f <- SC_FIT[SC_FIT$scene == scene, ]; lv <- sc_fit_level(f$top5[match(SC_EMO, f$emo)])
  lapply(seq_along(SC_EMO), function(i) HTML(sprintf("%s<i class='fit fit-%s'></i>", sc_short(SC_EMO[i]), lv[i])))
}

# 기능 1 결과 A: 후보 곡 지도 (가로 영어 가사 비중, 세로 고른 감정 비율, 주황 번호 = TOP 5)
sc_plot_f1_map <- function(scene, emo, eng = c(0, 100)) {
  r <- sc_recommend(scene, emo, eng); a <- SC$songs[SC$songs$scene == scene, ]; a$v <- a[[emo]] * 100
  a$inr <- a$eng_pct >= eng[1] & a$eng_pct <= eng[2]
  km <- mean(SC$songs[[emo]]) * 100
  p <- ggplot(a, aes(eng_pct, v)) +
    annotate("rect", xmin = eng[1], xmax = eng[2], ymin = -Inf, ymax = Inf, fill = "#fbe9df", alpha = .5) +
    geom_hline(yintercept = km, linetype = "22", colour = "#5b606a") +
    annotate("text", x = 100, y = km, label = sprintf("K-pop average %.1f%%", km), hjust = 1, vjust = -0.6, family = KFONT, size = 3.6, colour = "#5b606a") +
    geom_point(aes(colour = inr), size = 2.2, alpha = .75) +
    scale_colour_manual(values = c(`TRUE` = "#9aa0aa", `FALSE` = "#e4e6ea"), guide = "none") +
    scale_x_continuous(limits = c(0, 100), labels = function(x) paste0(x, "%")) + scale_y_continuous(labels = function(x) paste0(x, "%")) +
    labs(x = "English share of lyrics", y = sprintf("%s share", sc_short(emo))) + sc_theme(14) + theme(panel.grid.major.y = element_line(colour = "#eceef1"))
  if (nrow(r$top)) {
    t <- r$top; t$v <- t[[emo]] * 100; t$rk <- seq_len(nrow(t)); yr <- max(diff(range(a$v)), 1); t$xs <- t$eng_pct
    for (i in seq_len(nrow(t))[-1]) { j <- seq_len(i - 1); near <- abs(t$eng_pct[j] - t$eng_pct[i]) < 3 & abs(t$v[j] - t$v[i]) < yr * .05; t$xs[i] <- t$eng_pct[i] + 3.4 * sum(near) }
    p <- p + geom_point(data = t, aes(x = xs), colour = SCOL[["ko"]], size = 6.5) +
      geom_text(data = t, aes(x = xs, label = rk), colour = "white", family = KFONT, fontface = "bold", size = 3.8)
  }
  p
}

# 부록 기능 1-2: 장면마다 후보 곡 수와 영어 가사 비중 구성
sc_plot_a1_pool <- function() {
  s <- SC$songs; s$eb <- cut(s$eng_pct, c(-1, 10, 30, 101), labels = c("English <10%", "10–30%", "30% or more"))
  n <- as.data.frame(table(scene = s$scene, eb = s$eb)); tot <- tapply(n$Freq, n$scene, sum)
  n$scene <- factor(n$scene, names(sort(tot))); n$eb <- factor(n$eb, rev(levels(s$eb)))
  ggplot(n, aes(Freq, scene, fill = eb)) + geom_col(width = .7, colour = "white", linewidth = .5) +
    geom_text(data = data.frame(scene = names(tot), t = as.numeric(tot)), aes(t + 2, scene, label = paste0(t, " songs")), inherit.aes = FALSE, hjust = 0, family = KFONT, size = 3.8, fontface = "bold") +
    scale_fill_manual(values = c(`English <10%` = "#f3c6ad", `10–30%` = "#9cc1ec", `30% or more` = SCOL[["en"]]), name = NULL, breaks = levels(s$eb)) +
    scale_x_continuous(limits = c(0, 215), expand = c(0, 0)) + labs(x = sprintf("Number of candidate songs (%s K-pop songs with both a scene and emotions)", format(nrow(s), big.mark = ",")), y = NULL) +
    sc_theme(14) + theme(legend.position = "top", axis.text.y = element_text(size = 12.5, colour = SCOL[["ink"]]))
}

# 부록 기능 1-3: 장면마다 고를 만한 감정 수 (TOP 5 평균이 강함 20% 이상 / 보통 10–20% / 약함 10% 미만)
sc_plot_a1_fit <- function() {
  f <- SC_FIT; f$k <- factor(sc_fit_level(f$top5), c("강함", "보통", "약함"))
  m <- as.data.frame(table(scene = f$scene, k = f$k)); ok <- tapply(f$top5 >= 20, f$scene, sum)
  m$scene <- factor(m$scene, names(sort(ok))); m$k <- factor(m$k, c("약함", "보통", "강함"))
  ggplot(m, aes(Freq, scene, fill = k)) + geom_col(width = .7, colour = "white", linewidth = .5) +
    geom_text(aes(label = ifelse(Freq > 0, Freq, "")), position = position_stack(vjust = .5), family = KFONT, size = 3.7, fontface = "bold", colour = "white") +
    scale_fill_manual(values = c(강함 = SCOL[["ko"]], 보통 = "#f3c6ad", 약함 = "#c9ccd2"), labels = c(강함 = "Strong (20%+)", 보통 = "Moderate (10–20%)", 약함 = "Weak (<10%)"),
                      name = NULL, breaks = c("강함", "보통", "약함")) +
    scale_x_continuous(breaks = c(0, 6, 12, 18), expand = c(0, 0)) + labs(x = "Number of the 18 emotions, by how much of that emotion the TOP 5 contain on average", y = NULL) +
    sc_theme(14) + theme(legend.position = "top", axis.text.y = element_text(size = 12.5, colour = SCOL[["ink"]]))
}

# 부록 기능 1-3 표: 장면의 특징 감정(두 시기 평균, K-pop 평균의 몇 배, 그 장면에서 3% 이상인 감정만) + 고르면 TOP 5가 약한 감정
SC_LIFT2 <- sc_read("v8_lift_two_periods.csv", row.names = 1)
sc_a1_table <- function() {
  rows <- vapply(SC_SCENES, function(sc) {
    f <- SC_FIT[SC_FIT$scene == sc, ]; ok <- f$emo[f$smean >= 3]
    v <- unlist(SC_LIFT2[sc, ok]); top <- head(sort(v, decreasing = TRUE), 3)
    w <- f[f$top5 < 10, ]; w <- w[order(w$top5), ]
    sprintf("<tr><td>%s</td><td>%s</td><td>%s</td></tr>", scn(sc),
            paste(sprintf("%s %.1f×", vapply(sc_short(names(top)), emo, ""), top), collapse = " "),
            if (nrow(w)) paste(sprintf("%s %.0f%%", vapply(sc_short(w$emo), emo, ""), w$top5), collapse = " ") else "None")
  }, "")
  HTML(paste0("<table class='sum'><tr><th>Scene</th><th>Characteristic emotions of this scene (× the K-pop average)</th><th>Emotions with a weak TOP 5 if chosen (TOP 5 average)</th></tr>", paste(rows, collapse = ""), "</table>"))
}

# 부록 기능 1-4: 180개 조합의 TOP 5에 같은 곡이 얼마나 반복되나
SC_REPEAT <- local({ k <- unlist(lapply(SC_SCENES, function(sc) lapply(SC_EMO, function(e) { t <- sc_recommend(sc, e)$top; paste(t$title, t$artist) })))
  list(slots = length(k), songs = length(unique(k)), max = max(table(k))) })
