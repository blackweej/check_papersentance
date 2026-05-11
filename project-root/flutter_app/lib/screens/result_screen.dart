import 'package:flutter/material.dart';

import '../models/search_result.dart';
import '../widgets/sentence_card.dart';

/// 결과 출력 화면
class ResultScreen extends StatelessWidget {
  final SearchResult result;
  const ResultScreen({super.key, required this.result});

  @override
  Widget build(BuildContext context) {
    final results = result.results;
    return Scaffold(
      appBar: AppBar(
        title: Text('"${result.keyword}" 결과 (${result.totalCount}건)'),
      ),
      body: results.isEmpty
          ? const Center(
              child: Text(
                '검색 결과가 없습니다.',
                style: TextStyle(fontSize: 16, color: Colors.black54),
              ),
            )
          : ListView.builder(
              padding: const EdgeInsets.symmetric(vertical: 12),
              itemCount: results.length,
              itemBuilder: (_, i) => SentenceCard(sentence: results[i]),
            ),
    );
  }
}
