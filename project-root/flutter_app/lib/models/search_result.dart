import 'sentence_model.dart';

/// /ocr/search 응답 전체
class SearchResult {
  final String status;
  final String keyword;
  final int totalCount;
  final List<SentenceModel> results;

  const SearchResult({
    required this.status,
    required this.keyword,
    required this.totalCount,
    required this.results,
  });

  factory SearchResult.fromJson(Map<String, dynamic> json) {
    return SearchResult(
      status: json['status'] as String,
      keyword: json['keyword'] as String,
      totalCount: (json['total_count'] as int?) ??
          (json['results'] as List<dynamic>).length,
      results: (json['results'] as List<dynamic>)
          .map((e) => SentenceModel.fromJson(e as Map<String, dynamic>))
          .toList(),
    );
  }

  bool get isSuccess => status == 'success';
}
