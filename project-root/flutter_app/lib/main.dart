import 'package:flutter/material.dart';
import 'screens/home_screen.dart';

void main() {
  runApp(const OCRKeywordApp());
}

class OCRKeywordApp extends StatelessWidget {
  const OCRKeywordApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'OCR 키워드 검색',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.indigo),
        useMaterial3: true,
        fontFamily: 'NotoSansKR',
      ),
      home: const HomeScreen(),
    );
  }
}
