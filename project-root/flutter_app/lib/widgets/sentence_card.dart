import 'package:flutter/material.dart';

import '../models/sentence_model.dart';
import 'highlight_text.dart';

/// 매칭 결과 1건을 카드로 표시
class SentenceCard extends StatelessWidget {
  final SentenceModel sentence;

  const SentenceCard({super.key, required this.sentence});

  Color _badgeColor(String matchType) {
    switch (matchType) {
      case 'exact':
        return Colors.green;
      case 'synonym':
        return Colors.blue;
      case 'fuzzy':
        return Colors.orange;
      default:
        return Colors.grey;
    }
  }

  String _badgeLabel(String matchType) {
    switch (matchType) {
      case 'exact':
        return '정확 매칭';
      case 'synonym':
        return '동의어';
      case 'fuzzy':
        return '유사';
      default:
        return matchType;
    }
  }

  @override
  Widget build(BuildContext context) {
    final highlightLen = sentence.highlightEnd - sentence.highlightStart;

    return Card(
      margin: const EdgeInsets.symmetric(vertical: 6, horizontal: 12),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      elevation: 1,
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                  decoration: BoxDecoration(
                    color: _badgeColor(sentence.matchType).withOpacity(0.15),
                    borderRadius: BorderRadius.circular(8),
                  ),
                  child: Text(
                    _badgeLabel(sentence.matchType),
                    style: TextStyle(
                      color: _badgeColor(sentence.matchType),
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
                const SizedBox(width: 8),
                Text(
                  '${sentence.lineNumber}번째 줄',
                  style: const TextStyle(
                    color: Colors.black54,
                    fontSize: 12,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            HighlightText(
              text: sentence.sentence,
              highlightPositions: sentence.keywordPositions,
              highlightLength: highlightLen,
            ),
          ],
        ),
      ),
    );
  }
}
