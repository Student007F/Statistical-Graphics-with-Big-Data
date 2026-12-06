# =====================================================================
#  ui_parts.R : 1번 탭 전처리 · 데이터 자료 카드, 장면/감정 표기
#  - 표 대신 카드로 보여 주는 화면 조각입니다 (기본 Shiny 태그만 사용)
# =====================================================================

# ---- 장면 / 감정 표기 -------------------------------------------------
# 장면 = 네모 칸, 감정 = 둥근 칸. 줄글 안에서 튀지 않도록 글자 크기는 그대로 두고 테두리·배경만 다르게 합니다.
# 장면은 "English (한국어)"로, 감정은 영어 이름으로 보여 줍니다 (R/helpers.R의 SCN_EN, EMO_EN)
scn <- function(x) sprintf("<span class='scn'>%s</span>", scn_en(x))
emo <- function(x) sprintf("<span class='emo'>%s</span>", emo_en(x))
tag_legend <- function() div(class = "tag-legend", HTML(paste0("Notation: ", scn("이별"), " square box = scene (the situation the lyrics depict) · ",
                                                                 emo("Sad"), " rounded box = emotion · ", scn("이별"), " = the 3 breakup-related scenes (",
                                                                 scn_en("이별의 아픔"), " · ", scn_en("헤어짐"), " · ", scn_en("이별 후 회상"), ")")))

# ---- 전처리 단계 카드 ---------------------------------------------------
# steps: list(c(제목, 설명), ...)
step_cards <- function(steps, cls = "") {
  div(class = paste("steps", cls),
      lapply(seq_along(steps), function(i) div(class = "stepc",
        div(class = "num", i),
        div(class = "body", div(class = "t", steps[[i]][1]), div(class = "d", HTML(steps[[i]][2]))))))
}

EMO_STEPS <- list(
  c("18 emotions and tag words", "We took the 18 emotions and the English tag words for each emotion from the Hu &amp; Downie classification."),
  c("Linking Korean words", "We chose Korean words for each emotion using EVOKE and Park &amp; Min (2005), and added words for English songs."),
  c("Expanding inflected forms", "With the morphological analyzer Kiwi we expanded inflected forms, e.g. ‘슬프다 → 슬퍼, 슬픈, 슬펐던’. For English we added inflections with lemminflect."),
  c("Counting in lyrics", "Korean: when a word chunk starts with a dictionary form, the single longest form is counted. English: counted only when a word or phrase matches exactly."),
  c("Removing negations", "Negated emotion words such as ‘사랑 안 해’ or ‘not happy’ were removed from the counts.")
)

SC_STEPS <- list(
  c("Word frequency table", "A table counting how often each word appears in each song (<code>data1.csv</code>, 1,623 K-pop songs). Verbs and adjectives were merged into their base form (아파·아픈 → 아프다). The original lyric text was not used."),
  c("Korean words only", "English words were removed and scenes were found from Korean words only. The English share is compared separately after the scenes are found (step ⑤)."),
  c("Removing words unrelated to scenes", "We removed stopwords such as pronouns, adverbs and interjections, and ‘사랑·사랑아’, which spread across almost every scene. One-syllable nouns with particles attached, like ‘별이·별을’, were merged into the noun."),
  c("Removing too rare or too common words", "Words appearing in fewer than 8 songs or in more than 15% of songs were removed. However, 밤·별·꿈·술·춤·눈물 and the base forms in the emotion dictionary were kept."),
  c("TF-IDF scores", "Words common to all songs get a low score, and words concentrated in particular songs get a high score (sublinear tf)."),
  c("Finding 11 scenes with NMF", "The song × word score table was split into 11 scenes (nndsvda initialization, seed 2026). We compared 10 vs 11 scenes on word coherence (NPMI) and stability, and chose 11."),
  c("Assigning the dominant scene", "For each song we computed the shares of the 11 scenes, and the scene with the largest share became that song's dominant scene."),
  c("Naming the scenes", "The team named each scene in a meeting after looking at its top words. ‘Honorific Ballad Style (존댓말 발라드체)’, grouped by speech style (그대·~요) rather than content, was excluded from the analysis."),
  c("Merging with emotion results", "Emotion analysis results (18 emotion shares, English share) were attached by song ID. Songs dropped from the emotion analysis were also dropped from the scene analysis. Scenes were found in 1,623 K-pop songs; combined with the 1,604 songs of the emotion analysis, 1,603 songs are used. Steps ④–⑥ use 486 songs from 2006–10 and 279 songs from 2021–25 (songs without a dominant scene, or whose scene was excluded, are counted as ‘no dominant scene’).")
)

# ---- 두 가지 보정 카드 ---------------------------------------------------
fix_cards <- function(max_rep = NULL) {
  ex <- data.frame(n = c(1, 10, 60), v = log(1 + c(1, 10, 60)))
  bars <- lapply(seq_len(nrow(ex)), function(i) div(class = "lbar",
    span(class = "k", sprintf("%d×", ex$n[i])),
    div(class = "track", div(class = "fill", style = sprintf("width:%.0f%%", 100 * ex$v[i] / max(ex$v)))),
    span(class = "v", sprintf("%.2f", ex$v[i]))))
  div(class = "fixgrid",
    div(class = "fixc",
      div(class = "h", span(class = "no", "Fix 1"), "Log correction"),
      div(class = "row2", tags$b("Issue"), span(if (is.null(max_rep)) "When a chorus repeats the same word many times, one emotion becomes far too large."
                                              else HTML(sprintf("Because of chorus repetition, the same emotion was counted up to <b>%d times</b> in a single song.", max_rep)))),
      div(class = "row2", tags$b("Fix"), span(HTML("Counts of each word form were compressed with <code>ln(1 + count)</code> and then summed."))),
      div(class = "lbars", lapply(bars, identity)),
      div(class = "cap", "Even if a word appears 60 times, it counts only about 6 times as much as appearing once.")),
    div(class = "fixc",
      div(class = "h", span(class = "no", "Fix 2"), "Smoothing"),
      div(class = "row2", tags$b("Issue"), span("In songs with only 1–2 emotion words, a single word makes one emotion 100%.")),
      div(class = "row2", tags$b("Fix"), span("We added ‘2 virtual words shaped like the average’ to every song.")),
      div(class = "fbox", HTML("Share = (log value of the emotion + 2 × reference share) ÷ (song's total log value + 2)")),
      div(class = "cap", HTML("Reference share: the <b>chart mean</b> when comparing within K-pop, and the <b>overall mean</b> (Melon + Billboard) when comparing the two charts. The more words a song has, the smaller the effect."))))
}

# ---- 데이터 자료: 감정 사전 카드 -----------------------------------------
chips_of <- function(s, sep = ", ", cls = "") lapply(strsplit(s, sep, fixed = TRUE)[[1]], function(w) span(class = paste("wchip", cls), trimws(w)))

# 원래 표(구분 · 감정 · 한국어 이름 · 한국어 단어 수 · 대표 한국어 단어 · 영어 단어 수 · 대표 영어 단어)를 색·칩으로 읽기 쉽게
# 감정 이름은 영어(Hu & Downie 태그), 옆 칸에 팀이 붙인 한국어 이름. 대표 한국어 단어는 가사 단어라 그대로 둡니다.
dict_cards <- function(d, pal) {
  th <- function(...) tags$th(...)
  ko_nm <- setNames(names(EMO_EN), EMO_EN)[!duplicated(EMO_EN)]
  rows <- lapply(seq_len(nrow(d)), function(i) { e <- d$emotion[i]; col <- if (!is.na(pal[e])) pal[[e]] else "#9A9992"
    pos <- i <= 10
    tags$tr(class = if (i == 11) "grp-start",
      tags$td(span(class = if (pos) "gpill pos" else "gpill neg", if (pos) "Positive" else "Negative")),
      tags$td(class = "c-nm", span(class = "edot", style = sprintf("background:%s", col)), e),
      tags$td(class = "c-en", unname(ko_nm[e])),
      tags$td(class = "c-n", d$ko_n[i]),
      tags$td(div(class = "c-chips", chips_of(d$ko_top[i]))),
      tags$td(class = "c-n", d$en_n[i]),
      tags$td(div(class = "c-chips", chips_of(d$en_top[i], cls = "en")))) })
  tagList(
    div(class = "ctable-wrap", tags$table(class = "ctable dict",
      tags$thead(tags$tr(th("Type"), th("Emotion"), th("Korean label"), th(class = "c-n", "# Korean words"), th("Top Korean words"), th(class = "c-n", "# English words"), th("Top English words"))),
      tags$tbody(rows))),
    p(class = "note", "Emotion names are the Hu & Downie English tags. Top words = the 3 most frequent in lyrics (Korean lyric words are shown as they appear). # words = number of words in the dictionary. Dot before the emotion = its color in the ③-2 chart."))
}

# 장면 카테고리 표: 장면 이름은 "English (한국어)", 정의는 영어, 대표 단어는 가사 단어라 한국어 그대로
SCN_DEF_EN <- c(
  KO_K11_01 = "A relationship before both sides confirm their feelings, testing each other and approaching carefully",
  KO_K11_02 = "The moment two people are drawn to and move closer to each other, with eyes, heartbeat and lips",
  KO_K11_03 = "A night setting where thoughts, loneliness and excitement come and go (with sleep, drinks, rain and the moon)",
  KO_K11_04 = "Confessing feelings directly in words and making promises, like ‘I love you’, ‘thank you’, ‘only you’",
  KO_K11_05 = "Alone after a breakup, recalling memories and missing the other person",
  KO_K11_06 = "Self-expression of doing things my own way without caring what others say",
  KO_K11_07 = "Grouped by speech style (그대·~요) rather than content, so excluded from the scene analysis",
  KO_K11_08 = "A push-and-pull relationship with sulking, e.g. man·woman, ‘I don't know’·‘I don't like it’·‘what do I do’",
  KO_K11_09 = "The moment of breaking up: begging the other not to leave, or saying it's over",
  KO_K11_10 = "Being together in scenery such as the sky, wind, stars and sea",
  KO_K11_11 = "Talking about the pain and sadness after a breakup itself, like hurting, crying and tears")
scene_cards <- function(k) {
  mx <- max(k$pct_songs_dominant)
  rows <- lapply(seq_len(nrow(k)), function(i) { used <- k$use_in_analysis[i] == "사용"
    def <- SCN_DEF_EN[k$scene_id[i]]; if (is.na(def)) def <- k$definition[i]
    tags$tr(class = if (!used) "off",
      tags$td(class = "c-nm", HTML(scn(sub("^\\(삭제\\) ", "", k$scene_name[i])))),
      tags$td(class = "c-def", def),
      tags$td(div(class = "c-chips", chips_of(k$top10_words[i], sep = " · "))),
      tags$td(class = "c-share", span(sprintf("%d songs (%.1f%%)", k$n_songs_dominant[i], k$pct_songs_dominant[i])),
              div(class = "track", div(class = "fill", style = sprintf("width:%.0f%%", 100 * k$pct_songs_dominant[i] / mx)))),
      tags$td(span(class = if (used) "gpill use" else "gpill no", if (used) "Used" else "Excluded"))) })
  div(class = "ctable-wrap", tags$table(class = "ctable scene",
    tags$thead(tags$tr(tags$th("Scene"), tags$th("Definition"), tags$th("Top 10 words"), tags$th("Songs with this dominant scene (all 20 years)"), tags$th("Analysis"))),
    tags$tbody(rows)))
}
