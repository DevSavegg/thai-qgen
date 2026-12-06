# API changes

The server now answers JSON only. The HTML pages it used to render are gone, and the web app in
`frontend/` (built to `frontend/dist`) is served on the same origin. `openapi.yaml` describes
every operation; `backend/tests/test_contract.py` checks the running app against it.

## Edits to openapi.yaml

All edits are additive.

| where | change |
|---|---|
| `components/schemas/Health` | new optional property `inference` (`$ref: Inference`) |
| `components/schemas/Inference` | new schema: `backend` (`local` or `remote`), `reachable`, `round_trip_ms` (number or null), and, for a signed-in owner only, `models` (each `name`, `digest_match` boolean or null); no other fields |

## Behaviour notes for clients

- `GET /api/health` reports where inference runs (`inference`, from
  `qgen_api.health.inference_status()`). The probe reads the model server's model list only,
  with a short timeout, through the same client code as the jobs: a remote server gets the
  gateway's bearer token, so a healthy pod reports `reachable: true`, and while a configured
  fallback is in use the fallback is reported with `backend: "local"`. `digest_match` is null when
  there is no expected digest to compare with (always on a local server). The path is public,
  so `models` is sent only to a request with the owner's session: the model server may hold
  models unrelated to the app, and their names should not show through a tunnel or pod gateway.
- `Task.target` is always a string, as the document says. An item or scenario id comes as its
  decimal string (`"12"`), a file name or lesson id as before.
- `scenario_id` in the JSON and CSV exports, and on each item, is the stored scenario's row id
  (the same id as `GET /api/scenarios/{scenario_id}`).
- A per-day tester limit (`limit_reached`, 429) carries `Retry-After`: the seconds until the
  host's midnight. The practice rate limit (`rate_limited`) carries the window's seconds.
- `POST /api/lessons/samples` with a language outside the enum is 400 `invalid_request` (schema
  validation), not 404.
- `/docs` and `/redoc` are not served (their UI loads scripts from a CDN). `GET
  /api/openapi.json` still answers the generated schema.
- `next` after sign-in is the web app's business: the API never redirects, so the web app must
  accept only a local path (one `/`, no scheme, no `//`).
- Every error is `application/problem+json` (RFC 9457) with `code` from the documented enum, an
  unknown path or method under `/api` included (404 `not_found`), and a server fault (500
  `server_error`) carries the same security headers as any other answer.

## Routes: before and after

| before (HTML forms and pages) | after |
|---|---|
| `GET /login`, `POST /login` | `GET /api/auth/session`, `POST /api/auth/session` (page: web app `/login`) |
| `POST /logout` | `DELETE /api/auth/session` |
| `GET /setup`, `POST /setup` | `GET /api/auth/setup?code=`, `POST /api/auth/setup` |
| `GET /signup`, `POST /signup` | `GET /api/auth/signup?code=`, `POST /api/auth/signup` |
| `GET /reset`, `POST /reset` | `GET /api/auth/reset?code=`, `POST /api/auth/reset` |
| `GET /account`, `POST /account/password` | `GET /api/account`, `PUT /api/account/password` |
| `GET /admin` | `GET /api/admin/users`, `GET /api/admin/invites`, `GET /api/admin/password-resets`, `GET /api/admin/limits` |
| `POST /admin/users/{id}/disable`, `/enable` | `PATCH /api/admin/users/{user_id}` (`{"disabled": true or false}`) |
| `POST /admin/users/{id}/reset` | `POST /api/admin/users/{user_id}/password-resets` |
| `POST /admin/users/{id}/unlock` | `DELETE /api/admin/users/{user_id}/lock` |
| `POST /admin/invites`, `POST /admin/invites/{id}/revoke` | `POST /api/admin/invites`, `DELETE /api/admin/invites/{invite_id}` |
| `GET /how-it-works` | `GET /api/how-it-works` |
| `GET /`, `GET /lessons`, `POST /lessons` | `GET /api/lessons`, `POST /api/lessons` (multipart) |
| `POST /lessons/sample` | `POST /api/lessons/samples` |
| `GET /lessons/{id}`, `POST /lessons/{id}/delete` | `GET /api/lessons/{lesson_id}`, `DELETE /api/lessons/{lesson_id}` |
| `GET /jobs/new`, `POST /jobs` | `GET /api/meta` (the composer's choices), `POST /api/jobs` |
| `GET /jobs` | `GET /api/jobs` |
| `GET /jobs/{id}` | `GET /api/jobs/{job_id}/view` (and `/events`, `/items`, `/result`) |
| `GET /jobs/{id}/inspector` | `GET /api/jobs/{job_id}/inspector` |
| `GET /jobs/{id}/export.{fmt}` | `GET /api/jobs/{job_id}/exports/{format}` |
| `POST /jobs/{id}/reroll`, `POST /jobs/{id}/reroll/stop` (and the `/api/...` pair) | `POST`, `GET`, `DELETE /api/jobs/{job_id}/reroll` |
| `GET /jobs/{id}/items/{item}/edit`, `POST` the same | `GET /api/items/{item_id}`, `PATCH /api/items/{item_id}` |
| `POST /jobs/{id}/items/{item}/{action}` and `POST /api/items/{id}/{action}`: `delete` | `DELETE /api/items/{item_id}` |
| the same, `restore` / `revert` | `POST /api/items/{item_id}/restore`, `POST /api/items/{item_id}/revert` |
| the same, `keep` / `unkeep` | `PUT /api/items/{item_id}/keep`, `DELETE /api/items/{item_id}/keep` |
| the same, `regenerate` | `POST /api/items/{item_id}/regenerations` |
| `GET /jobs/{id}/scenarios/{s}/edit`, `POST` the same | `GET /api/scenarios/{scenario_id}`, `PATCH /api/scenarios/{scenario_id}` |
| `POST /jobs/{id}/scenarios/{s}/regenerate` | `POST /api/scenarios/{scenario_id}/regenerations` |
| `POST /jobs/{id}/share`, `POST /jobs/{id}/share/revoke` | `PUT /api/jobs/{job_id}/share`, `DELETE /api/jobs/{job_id}/share` (and `GET`) |
| `GET /jobs/{id}/practice` | `GET /api/jobs/{job_id}/practice` |
| `GET /p/{token}` | `GET /api/practice/{token}` (page: web app `/p/{token}`, with `X-Robots-Tag`) |
| `GET /api/tasks/{id}` | `GET /api/tasks/{task_id}`, plus `GET /api/tasks` |
| none | `GET /api/health` |
| `/static/*` | the web app's files from `frontend/dist` (`/assets/*`, `/fonts/*` and root files) |

Every path outside `/api` that is not a file of the build answers the web app's `index.html`.

## Modules

Removed from `backend/qgen_api`: `pages.py`, `setpage.py`, `markup.py`, `accountpages.py`,
`accountroutes.py` and `static/`. The JSON API lives in `routes/` (one module per tag), with
`schemas.py` (request bodies), `problems.py` (errors), `services.py` and `views.py` (what the
routes do and answer), `health.py` (the inference probe) and `spa.py` (serving the build).

## Tests

The HTML-asserting tests were rewritten as JSON tests; shared fakes and request helpers moved to
`backend/tests/fixtures/` and the fixtures to `backend/tests/conftest.py`.

| file | before | after | change |
|---|---|---|---|
| test_app.py, now test_api.py | 46 | 46 | one test moved to test_spa.py; `test_json_bodies_must_be_sent_as_json` added |
| test_accounts.py | 22 | 22 | four renamed (below) |
| test_app_scenarios.py, now test_api_scenarios.py | 15 | 15 | none |
| test_keep_reroll.py | 7 | 7 | none |
| test_teacher.py | 20 | 20 | none |
| test_question_lang.py | 34 | 34 | none |
| test_contract.py | none | 7 | new |
| test_spa.py | none | 25 | new |
| total | 144 | 176 | +32 |

Counts are collected tests (each parametrized case counts once).

## Old test to new test

### test_app.py -> test_api.py (46 collected, 46 after)

| old test | new test |
|---|---|
| test_upload_lists_a_lesson_shows_its_chunks_and_indexes_it | same name |
| test_bad_and_repeated_uploads_are_reported | same name |
| test_a_scanned_pdf_is_read_with_ocr_in_the_background | same name |
| test_a_text_pdf_is_added_at_once_with_its_page_record | same name |
| test_the_upload_ocr_choice_is_honoured | same name |
| test_an_extract_task_that_fails_shows_why | same name |
| test_a_job_on_a_lesson_read_with_ocr_shows_the_extract_stage | same name |
| test_deleting_a_lesson_removes_its_vectors_but_keeps_the_finished_set | same name |
| test_the_sample_lesson_and_how_each_lesson_was_read | same name |
| test_a_whole_lesson_job_from_the_form_runs_through_the_worker | same name |
| test_form_errors_come_back_with_a_message | same name |
| test_presets_and_the_verifier_switch_become_the_job_request | same name |
| test_a_topic_job_and_its_inspector | same name |
| test_a_blank_topic_makes_a_set_over_the_chosen_lessons_whole | same name |
| test_the_inspector_shows_stage_numbers_calls_and_attempts | same name |
| test_a_job_whose_generator_is_down_finishes_with_errors | same name |
| test_a_job_that_raises_is_shown_as_failed | same name |
| test_edit_keeps_the_original_and_checks_the_edited_item | same name |
| test_revert_restores_the_generated_original_and_its_checks | same name |
| test_revert_after_a_regeneration_restores_the_regenerated_checks | same name |
| test_the_edit_form_refuses_empty_or_repeated_options | same name |
| test_regenerate_runs_through_the_worker_and_shows_in_the_inspector | same name |
| test_delete_and_restore_move_an_item_out_of_the_set_and_back | same name |
| test_api_edit_and_items | same name |
| test_exports_hold_the_set_in_docx_csv_and_json | same name |
| test_exports_defuse_formulas_and_control_characters | same name |
| test_the_worker_thread_runs_a_queued_job | same name |
| test_a_second_click_reuses_a_task_but_a_new_edit_gets_a_new_check | same name |
| test_jobs_left_running_are_marked_failed_at_startup | same name |
| test_posts_from_another_site_are_refused | same name |
| test_lesson_and_model_text_is_escaped_everywhere | test_api.py: test_lesson_and_model_text_comes_back_as_data_never_as_markup |
| test_a_running_job_is_described_in_plain_words | same name |
| test_a_card_says_passed_needs_review_or_failed | same name |
| test_how_it_works_shows_the_stages_and_the_sets_to_open | same name |
| test_every_page_is_offline_with_a_skip_link_live_region_and_real_disclosures | test_spa.py: test_every_app_path_falls_back_to_the_page_with_no_store_and_the_full_csp, test_the_page_csp_names_no_other_origin (the page markup itself is the web app's, tested in frontend/) |
| test_where_to_tune_covers_every_check_and_names_real_knobs | same name |
| test_the_composer_offers_types_options_forms_and_fifty_questions | same name |
| test_the_composer_checks_types_and_option_counts | same name |
| test_a_mixed_set_shows_every_type_its_tags_and_the_key_spread | same name |
| test_select_all_and_true_false_questions_can_be_edited_and_regenerated | same name |
| test_exports_carry_every_type_the_form_and_the_instructions | same name |
| test_a_slide_deck_question_shows_its_slide | same name |
| test_moodle_xml_parses_back_with_every_type | same name |
| test_gift_is_valid_and_escapes_its_special_characters | same name |
| test_the_kahoot_sheet_follows_the_template_and_names_what_is_left_out | same name |
| test_the_export_menu_offers_the_quiz_platforms | same name |

### test_accounts.py -> test_accounts.py (22 collected, 22 after)

| old test | new test |
|---|---|
| test_setup_makes_the_owner_once_and_keeps_the_root_library_theirs | same name |
| test_invites_work_once_and_until_they_expire_or_are_revoked | same name |
| test_signup_checks_the_username_and_password | same name |
| test_login_succeeds_fails_alike_and_locks_after_five_failures | same name |
| test_sessions_slide_expire_end_and_are_revoked | same name |
| test_signing_out_when_the_session_is_due_a_refresh_clears_the_cookie_once | same name |
| test_a_sign_in_checked_against_the_old_password_gets_no_session | same name |
| test_an_unexpected_error_still_gets_the_security_headers | same name |
| test_a_password_reset_works_once_for_a_day_and_signs_out_everywhere | same name |
| test_admin_routes_are_the_owners_and_every_other_route_needs_a_session | same name |
| test_testers_cannot_reach_each_others_lessons_sets_items_or_exports | same name |
| test_a_folder_left_by_another_account_is_moved_aside | same name |
| test_the_upload_size_limit_and_the_owners_own | same name |
| test_the_ocr_and_question_set_limits_and_the_owner_is_exempt | same name |
| test_limits_come_from_the_environment | same name |
| test_next_is_only_ever_a_local_path | test_accounts.py: test_the_session_state_says_who_is_signed_in_and_the_rules (the API never redirects; `next` is checked by the web app) |
| test_the_cookie_is_secure_behind_ngroks_https | test_accounts.py: test_the_cookie_is_secure_behind_an_https_proxy |
| test_every_response_has_the_security_headers_and_static_files_cache | test_accounts.py: test_every_response_has_the_security_headers (file cache rules: test_spa) |
| test_the_sign_in_pages_are_offline_with_the_glyph_field_behind_one_card | test_accounts.py: test_public_paths_work_signed_out |
| test_the_worker_takes_the_spaces_in_turn | same name |
| test_queued_work_in_a_testers_space_resumes_after_a_restart | same name |
| test_disabling_a_tester_stops_their_waiting_work | same name |

### test_app_scenarios.py -> test_api_scenarios.py (15 collected, 15 after)

| old test | new test |
|---|---|
| test_the_composer_offers_scenario_sets_behind_the_question_style | same name |
| test_the_composer_form_starts_a_scenario_set | same name |
| test_scenario_requests_outside_the_limits_are_refused | same name |
| test_a_scenario_set_runs_and_groups_its_questions_under_the_scenario | same name |
| test_editing_the_scenario_checks_it_and_its_questions_again | same name |
| test_regenerating_the_scenario_rewrites_it_and_its_questions | same name |
| test_a_scenario_question_keeps_its_own_regenerate_and_edit | same name |
| test_exports_carry_the_scenario | same name |
| test_standalone_sets_export_and_group_as_before | same name |
| test_practice_shows_the_scenario_above_its_questions | same name |

### test_keep_reroll.py -> test_keep_reroll.py (7 collected, 7 after)

| old test | new test |
|---|---|
| test_keep_anyway_passes_a_failing_question_until_undone_or_rewritten | same name |
| test_reroll_runs_each_question_up_to_the_cap | same name |
| test_reroll_ends_when_the_question_passes | same name |
| test_stop_cancels_the_waiting_tries | same name |
| test_reroll_leaves_deleted_kept_and_edited_questions_alone | same name |
| test_a_queued_job_runs_before_the_next_reroll_try | same name |
| test_the_event_stream_stays_open_while_a_reroll_runs | same name |

### test_teacher.py -> test_teacher.py (20 collected, 20 after)

| old test | new test |
|---|---|
| test_events_of_a_finished_set_send_its_state_once_and_end | same name |
| test_events_of_a_queued_set_end_after_the_streams_longest_life | same name |
| test_events_need_a_session_and_a_set_in_this_space | same name |
| test_job_events_send_changes_only_with_heartbeats_and_stop_when_finished | same name |
| test_job_events_stop_when_the_browser_leaves_or_the_set_is_gone | same name |
| test_a_second_set_from_a_lesson_rejects_the_first_sets_questions | same name |
| test_the_bank_can_be_switched_off | same name |
| test_the_composer_has_the_bank_switch_on_by_default | same name |
| test_earlier_questions_count_this_lesson_before_the_job_and_skip_deleted | same name |
| test_check_duplicates_names_a_bank_question_and_counts_the_rest_after_it | same name |
| test_a_practice_link_opens_the_set_without_an_account | same name |
| test_the_link_stays_the_same_until_revoked_then_answers_404 | same name |
| test_unknown_links_and_unfinished_sets_give_404 | same name |
| test_practice_links_are_rate_limited_per_client | same name |
| test_rate_limit_window_slides_and_forgets_quiet_clients | same name |
| test_the_preview_and_the_share_actions_need_the_sets_owner | same name |
| test_a_disabled_owners_link_stops_working | same name |
| test_the_wayground_sheet_follows_the_template | same name |
| test_a_question_with_more_options_than_the_template_is_left_out | same name |
| test_the_export_menu_offers_wayground | same name |

### test_question_lang.py -> test_question_lang.py (34 collected, 34 after)

| old test | new test |
|---|---|
| test_the_lesson_language_gives_the_same_prompt_as_before | same name |
| test_the_revision_is_bumped_for_the_question_language | same name |
| test_thai_lesson_english_questions_full_prompt | same name |
| test_english_lesson_thai_questions_full_prompt | same name |
| test_other_types_get_the_cross_language_reminder | same name |
| test_short_prompt_names_the_question_language | same name |
| test_shared_prefix_layout_swaps_every_language_rule | same name |
| test_cross_language_texts_have_no_ellipsis_or_slash_patterns | same name |
| test_cross_language_scenarios | same name |
| test_question_language_resolves_and_rejects_unknown_languages | same name |
| test_language_check_english_questions_from_a_thai_lesson | same name |
| test_language_check_thai_questions_from_an_english_lesson | same name |
| test_language_check_rejects_translated_evidence | same name |
| test_language_check_still_fails_the_wrong_question_language | same name |
| test_stem_echo_true_false_across_languages_never_counts_a_copy | same name |
| test_stem_echo_compares_stem_and_keys_in_the_question_language | same name |
| test_run_checks_matches_evidence_in_the_lesson_and_wording_in_the_question_language | same name |
| test_job_request_defaults_to_the_lesson_language_and_validates | same name |
| test_cli_has_question_lang | same name |
| test_composer_passes_the_question_language | same name |
| test_set_page_note_only_when_the_languages_differ | same name |
