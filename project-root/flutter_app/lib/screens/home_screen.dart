import 'package:flutter/material.dart';

import '../widgets/keyword_input.dart';
import 'camera_screen.dart';

/// 메인 화면 — 키워드 입력 → 카메라/갤러리 화면으로 이동
class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final _keywordController = TextEditingController();

  @override
  void dispose() {
    _keywordController.dispose();
    super.dispose();
  }

  void _goToCameraScreen() {
    final keyword = _keywordController.text.trim();
    if (keyword.isEmpty) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('키워드를 먼저 입력해주세요.')),
      );
      return;
    }
    Navigator.of(context).push(
      MaterialPageRoute(
        builder: (_) => CameraScreen(keyword: keyword),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('OCR 키워드 검색'),
      ),
      body: Padding(
        padding: const EdgeInsets.all(20),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            const Text(
              '부동산 서류에서 원하는 키워드가 포함된\n문장을 빠르게 찾아드립니다.',
              style: TextStyle(fontSize: 16),
            ),
            const SizedBox(height: 24),
            KeywordInput(
              controller: _keywordController,
              onSubmitted: (_) => _goToCameraScreen(),
            ),
            const SizedBox(height: 16),
            ElevatedButton.icon(
              onPressed: _goToCameraScreen,
              icon: const Icon(Icons.camera_alt),
              label: const Text('이미지 선택 / 촬영'),
              style: ElevatedButton.styleFrom(
                padding: const EdgeInsets.symmetric(vertical: 14),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(12),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
