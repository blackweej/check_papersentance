import 'package:flutter/material.dart';

/// 키워드 입력 위젯
class KeywordInput extends StatelessWidget {
  final TextEditingController controller;
  final ValueChanged<String>? onSubmitted;
  final String hintText;

  const KeywordInput({
    super.key,
    required this.controller,
    this.onSubmitted,
    this.hintText = '검색할 키워드를 입력하세요 (예: 근저당권)',
  });

  @override
  Widget build(BuildContext context) {
    return TextField(
      controller: controller,
      textInputAction: TextInputAction.search,
      onSubmitted: onSubmitted,
      decoration: InputDecoration(
        hintText: hintText,
        prefixIcon: const Icon(Icons.search),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
        ),
        contentPadding:
            const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
      ),
    );
  }
}
