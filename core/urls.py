from django.urls import path
from django.shortcuts import redirect
from . import views

app_name = "core"

def leaderboard_redirect(request):
    """Redirect generic leaderboard to authors leaderboard"""
    return redirect('core:authors_lb')


def _mode_urls(mode):
    """Leaderboard and tier pages for "authors" or "works".

    Leaderboards can be narrowed to one judge (by/<scope_key>/), one tier
    (tier/<n>/) or both; each has numbered pages.
    """
    urls = []
    for judge, judge_name in (("", ""), ("by/<str:scope_key>/", "_scoped")):
        view = views.scoped_leaderboard if judge else views.overall_leaderboard
        for tier, tier_name in (("", ""), ("tier/<int:tier>/", "_tier")):
            route, name = f"leaderboard/{mode}/{judge}{tier}", f"{mode}_lb{judge_name}{tier_name}"
            urls.append(path(route, view, {"mode": mode}, name=name))
            urls.append(path(f"{route}page/<int:page>/", view, {"mode": mode}, name=f"{name}_page"))
        urls.append(path(f"tiers/{mode}/{judge}", views.tiers, {"mode": mode}, name=f"{mode}_tiers{judge_name}"))
    return urls


urlpatterns = [
    path("", views.home, name="home"),
    path("about/", views.about, name="about"),
    path("leaderboard/", leaderboard_redirect, name="leaderboard"),
    *_mode_urls("authors"),
    *_mode_urls("works"),
    path("judges/", views.judges, name="judges"),
    path("search/", views.search, name="search"),
    path("search-data.json", views.search_data, name="search_data"),
    path("recent/", views.recent_results, name="recent"),
    path("author/<int:pk>/", views.author_detail, name="author_detail"),
    path("author/<int:pk>/comparisons/", views.author_comparisons, name="author_comparisons"),
    path("author/<int:pk>/comparisons/page/<int:page>/", views.author_comparisons, name="author_comparisons_page"),
    path("work/<int:pk>/", views.work_detail, name="work_detail"),
    path("work/<int:pk>/comparisons/", views.work_comparisons, name="work_comparisons"),
    path("work/<int:pk>/comparisons/page/<int:page>/", views.work_comparisons, name="work_comparisons_page"),
]
