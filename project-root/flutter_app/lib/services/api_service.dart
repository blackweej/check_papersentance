import 'dart:io';

import 'package:dio/dio.dart';

import '../models/search_result.dart';

/// 서버 통신 서비스
class ApiService {
  ApiService({String? baseUrl})
      : _dio = Dio(
          BaseOptions(
            baseUrl: baseUrl ?? defaultBaseUrl,
            connectTimeout: const Duration(seconds: 10),
            receiveTimeout: const Duration(seconds: 60),
          ),
        );

  /// 안드로이드 에뮬레이터 → 호스트는 10.0.2.2.
  /// 실기기 사용 시 PC IP로 교체.
  static const String defaultBaseUrl = 'http://10.0.2.2:8000';

  final Dio _dio;

  /// 서버 헬스 체크
  Future<bool> healthCheck() async {
    try {
      final res = await _dio.get('/ocr/health');
      return res.statusCode == 200;
    } catch (_) {
      return false;
    }
  }

  /// 이미지 + 키워드 → 검색 결과
  Future<SearchResult> searchKeyword({
    required File imageFile,
    required String keyword,
  }) async {
    final formData = FormData.fromMap({
      'image': await MultipartFile.fromFile(
        imageFile.path,
        filename: imageFile.uri.pathSegments.last,
      ),
      'keyword': keyword,
    });

    final res = await _dio.post(
      '/ocr/search',
      data: formData,
      options: Options(contentType: 'multipart/form-data'),
    );

    if (res.statusCode != 200 || res.data == null) {
      throw Exception('OCR 검색 실패: status=${res.statusCode}');
    }
    return SearchResult.fromJson(res.data as Map<String, dynamic>);
  }
}
