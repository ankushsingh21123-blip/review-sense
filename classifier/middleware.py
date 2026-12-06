import json

from django.http import JsonResponse


class JsonErrorMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        return self.get_response(request)

    def process_exception(self, request, exception):
        return JsonResponse(
            {"error": "internal_error", "detail": str(exception)}, status=500
        )


def bad_request(detail):
    return JsonResponse({"error": "bad_request", "detail": detail}, status=400)
