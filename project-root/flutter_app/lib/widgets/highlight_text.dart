import 'package:flutter/material.dart';

/// 키워드(또는 매칭 토큰) 위치를 노란 배경으로 강조 표시.
class HighlightText extends StatelessWidget {
  final String text;
  final List<int> highlightPositions; // 시작 인덱스들
  final int highlightLength;          // 강조 길이
  final TextStyle? baseStyle;
  final Color highlightColor;

  const HighlightText({
    super.key,
    required this.text,
    required this.highlightPositions,
    required this.highlightLength,
    this.baseStyle,
    this.highlightColor = const Color(0xFFFFF59D), // amber 200
  });

  @override
  Widget build(BuildContext context) {
    final base = baseStyle ?? const TextStyle(fontSize: 16, color: Colors.black87);
    if (highlightPositions.isEmpty || highlightLength <= 0) {
      return Text(text, style: base);
    }

    final ranges = highlightPositions
        .where((s) => s >= 0 && s < text.length)
        .map((s) => MapEntry(s, (s + highlightLength).clamp(0, text.length)))
        .toList()
      ..sort((a, b) => a.key.compareTo(b.key));

    final spans = <TextSpan>[];
    int cursor = 0;
    for (final r in ranges) {
      if (r.key < cursor) continue;
      if (cursor < r.key) {
        spans.add(TextSpan(text: text.substring(cursor, r.key), style: base));
      }
      spans.add(TextSpan(
        text: text.substring(r.key, r.value),
        style: base.copyWith(
          backgroundColor: highlightColor,
          fontWeight: FontWeight.bold,
        ),
      ));
      cursor = r.value;
    }
    if (cursor < text.length) {
      spans.add(TextSpan(text: text.substring(cursor), style: base));
    }

    return RichText(text: TextSpan(children: spans));
  }
}
