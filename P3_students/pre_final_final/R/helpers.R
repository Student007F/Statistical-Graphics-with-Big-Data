# =====================================================================
#  helpers.R : 숫자 표기, 화면 조각(기본 Shiny 요소만 사용), 그래프 테마
#  + 영어 화면용 이름표 (감정 이름 → 영어, 장면 이름 → "English (한국어)")
# =====================================================================
suppressPackageStartupMessages({ library(shiny); library(ggplot2) })

# ---- 영어 화면용 이름표 ---------------------------------------------------
# 감정 이름: Hu & Downie(2010) 영어 태그로 표시 (계산은 그대로, 결과의 이름표만 교체)
# 한국어 가사 단어(사랑, 눈물, 슬프다 …)는 분석 대상이므로 번역하지 않습니다.
EMO_EN <- c("평온" = "Calm", "몽환" = "Dreamy", "로맨틱" = "Romantic", "진심" = "Earnest", "희망" = "Hopeful",
            "행복" = "Glad", "쾌활" = "Cheerful", "신남" = "Gleeful", "흥분" = "Excited", "자신감" = "Confident",
            "분노" = "Angry", "공격적" = "Aggressive", "불안" = "Anxious", "비관" = "Cynical", "우울" = "Gloomy",
            "슬픔" = "Sad", "비탄" = "Mournful", "비탄·이별" = "Mournful", "생각에 잠김·그리움" = "Brooding", "그리움" = "Brooding")
# 결과 안의 다른 이름표 (영어 비율 구간 등)
LAB_EN <- c("빌보드" = "Billboard", "K-pop 영어 0%" = "K-pop, 0% English", "K-pop 영어 0–50%" = "K-pop, 0–50% English",
            "K-pop 영어 50% 이상" = "K-pop, 50%+ English", "영어 0%" = "0% English", "영어 0–50%" = "0–50% English",
            "영어 50% 이상" = "50%+ English", "50% 이상" = "50%+", "영어 1% 미만" = "<1% English", "영어 1–30%" = "1–30% English",
            "영어 30% 이상" = "30%+ English")
RELABEL <- c(EMO_EN, LAB_EN)
# 결과(리스트, 표, 벡터)의 값 · 이름 · 행/열 이름 · factor 수준 중 RELABEL과 똑같은 글자만 바꿉니다
relabel <- function(x, map = RELABEL) {
  ren <- function(v) { if (!is.character(v)) return(v); i <- match(v, names(map)); v[!is.na(i)] <- unname(map[i[!is.na(i)]]); v }
  if (is.factor(x)) levels(x) <- ren(levels(x))
  else if (is.list(x)) x[] <- lapply(x, relabel, map = map)
  else if (is.character(x)) x <- ren(x)
  if (!is.null(names(x))) names(x) <- ren(names(x))
  if (!is.null(dimnames(x))) dimnames(x) <- lapply(dimnames(x), ren)
  x
}
# 감정 이름을 영어로 (이미 영어면 그대로)
emo_en <- function(x) relabel(x, EMO_EN)

# 장면 이름: 본문 · 표에서는 "English (한국어)", 그래프에서는 한국어 그대로 씁니다
SCN_EN <- c("썸" = "Almost Dating", "끌림·설렘의 순간" = "Moment of Attraction", "끌림·설렘" = "Attraction",
            "밤 감성" = "Night Mood", "감정 고백" = "Confession", "이별 후 회상" = "Post-Breakup Memories",
            "자기 주장·당당함" = "Self-Assertion", "당당함" = "Self-Assertion", "존댓말 발라드체" = "Honorific Ballad Style",
            "밀당·투정" = "Push & Pull", "밀당" = "Push & Pull", "헤어짐" = "Breaking Up", "자연·풍경" = "Nature & Scenery",
            "이별의 아픔" = "Heartbreak", "이별" = "Breakup", "기타" = "No dominant scene")
scn_en <- function(x) vapply(as.character(x), function(s) {
  if (s == "기타") return("No dominant scene"); e <- SCN_EN[s]; if (is.na(e)) s else sprintf("%s (%s)", e, s) }, "", USE.NAMES = FALSE)

# ---- 그래프 색 ----------------------------------------------------------
COL <- c(M = "#e3120b", B = "#2e6f8e", ghost = "#b9c3ca", ink = "#121212", mute = "#5b6670")

# ---- 한글 글꼴 (윈도우: 맑은 고딕) --------------------------------------
KFONT <- if (.Platform$OS.type == "windows") "Malgun Gothic" else "Noto Sans CJK KR"
if (.Platform$OS.type == "windows") try(grDevices::windowsFonts("Malgun Gothic" = grDevices::windowsFont("Malgun Gothic")), silent = TRUE)
theme_app <- function(base = 14) {
  theme_minimal(base_size = base, base_family = KFONT) +
    theme(panel.grid.minor = element_blank(), legend.position = "top", legend.title = element_blank(),
          strip.text = element_text(face = "bold", hjust = 0))
}

# ---- 숫자 표기 ----------------------------------------------------------
pc   <- function(x, d = 1) paste0(formatC(x * 100, format = "f", digits = d), "%")
pp   <- function(x, d = 1) { v <- round(x * 100, d); paste0(ifelse(v > 0, "+", ifelse(v < 0, "−", "")), formatC(abs(v), format = "f", digits = d)) }
num  <- function(x, d = 3) formatC(x, format = "f", digits = d)
pval <- function(p) ifelse(p < 0.001, "p < 0.001", paste0("p = ", formatC(p, format = "f", digits = 3)))
josa <- function(w, a = "이", b = "가") { ch <- utf8ToInt(substr(w, nchar(w), nchar(w))) - 44032; paste0(w, if (ch >= 0 && ch < 11172 && ch %% 28 != 0) a else b) }

# ---- 화면 조각 (기본 Shiny 요소) ------------------------------------------
# 핵심 숫자: list(c(값, 설명), ...) → 한 줄에 칸 나눠 보여 줌
vbox <- function(items) {
  w <- max(2, floor(12 / length(items)))
  fluidRow(lapply(items, function(x) column(w, wellPanel(h3(HTML(x[1])), p(HTML(x[2]))))))
}
# "What we learned"
ins <- function(items, title = "What we learned") tagList(h4(title), tags$ol(lapply(items, function(x) tags$li(HTML(x)))))
# "Files used · How it was calculated" (click to expand)
# steps = numbered calculation steps, note = unnumbered lines
how <- function(files = NULL, steps = NULL, note = NULL) {
  tags$details(tags$summary(tags$b(if (length(files)) "Files used · How it was calculated (click to expand)" else "How it was calculated (click to expand)")),
    if (length(files)) p(tags$b("Files used: "), HTML(paste(sprintf("<code>%s</code>", files), collapse = ", "))),
    if (length(note)) lapply(note, function(s) p(HTML(s))),
    if (length(steps)) tags$ol(lapply(steps, function(s) tags$li(HTML(s)))))
}
sec <- function(text) tagList(hr(), h3(text))

# ---- 공통 설명 문장 -------------------------------------------------------
TXT <- list(
  keep  = "We removed foreign songs on Melon whose <code>category</code> is Pop, and songs with no words from the 18 emotion dictionaries (K-pop 1,604 songs, Billboard 1,702 songs).",
  log   = "Values in <code>song_emotion_counts_log.xlsx</code> are counts of each emotion-word <b>form</b> transformed to ln(1 + count), then summed by emotion.",
  smG   = "Smoothing: share = (emotion log value + 2 × reference share) ÷ (song's total log value + 2). The reference share is the <b>group mean</b> (Melon mean for Melon songs, Billboard mean for Billboard songs).",
  smO   = "Smoothing: share = (emotion log value + 2 × reference share) ÷ (song's total log value + 2). To compare both charts on the same basis, the reference share is the <b>overall mean</b> (Melon + Billboard).",
  trend = "Trend: each song's emotion share was regressed on year (share ~ year). Slope × 10 = change per decade (%p).",
  bh    = "Because 18 emotions are tested at once, a Benjamini–Hochberg adjusted q-value below 0.05 counts as ‘significant’.",
  cos   = "Distance = 1 − cosine similarity. Cosine similarity = Σ(a × b) ÷ (√Σa² × √Σb²), where a and b are the 18 emotion shares of two songs (or two means)."
)
