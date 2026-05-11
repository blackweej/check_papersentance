/// 매칭된 문장 1건
class SentenceModel {
  final String sentence;
  final int lineNumber;
  final String matchType;       // exact | fuzzy | synonym
  final int highlightStart;
  final int highlightEnd;
  final List<int> keywordPositions;

  const SentenceModel({
    required this.sentence,
    required this.lineNumber,
    required this.matchType,
    required this.highlightStart,
    required this.highlightEnd,
    required this.keywordPositions,
  });

  factory SentenceModel.fromJson(Map<String, dynamic> json) {
    return SentenceModel(
      sentence: json['sentence'] as String,
      lineNumber: json['line_number'] as int,
      matchType: json['match_type'] as String,
      highlightStart: json['highlight_start'] as int,
      highlightEnd: json['highlight_end'] as int,
      keywordPositions: (json['keyword_positions'] as List<dynamic>? ?? [])
          .map((e) => e as int)
          .toList(),
    );
  }

  Map<String, dynamic> toJson() => {
        'sentence': sentence,
        'line_number': lineNumber,
        'match_type': matchType,
        'highlight_start': highlightStart,
        'highlight_end': highlightEnd,
        'keyword_positions': keywordPositions,
      };
}
