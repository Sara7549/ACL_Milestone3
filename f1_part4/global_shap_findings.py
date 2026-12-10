"""SHAP findings for the RANDOM FOREST served by the app (Milestone 3), passed to the explanation
prompt as the 'global importance' context. Numbers are the mean |SHAP| (probability scale, shap.TreeExplainer)
over a sample of rows of the feature table."""
GLOBAL_SHAP_FINDINGS = [
    "For the random forest the starting grid and qualifying position are by far the most important features, "
    "followed by recent team and driver form.",
    "Top features by mean |SHAP| (probability scale): quali_filled 0.029, grid_clean 0.029, grid_frac 0.028, "
    "team_best_grid 0.015, drv_points_share_l5 0.015.",
    "A front-row grid slot, a team with good recent grid positions and strong recent driver form push the model's "
    "podium probability up; a poor grid slot pushes it down.",
    "These describe what the model relies on, not what causes a podium. The model was trained on 1950-2017 data "
    "(validated on 2018-2020, tested on 2021-2024) and uses only information known after qualifying.",
]

# """SHAP / permutation findings of the Milestone 1 notebook (Part 8.2 / 8.4), passed to the explanation
# prompt as the 'global importance' context. Numbers are copied from the notebook output."""
# GLOBAL_SHAP_FINDINGS = [
#     "Across the validation seasons the starting grid is by far the most important feature group for the model "
#     "(grid, qualifying, driver form, team form and standings matter in that order; the race-context group is ~0).",
#     "Top features by mean |SHAP| (probability scale): grid_clean 0.025, quali_filled 0.025, grid_frac 0.025, "
#     "drv_podium_l5 0.021, ds_points_before 0.015.",
#     "A front-row grid slot and recent podiums push the model's podium probability up; a poor grid slot pushes it down.",
#     "These describe what the model relies on, not what causes a podium. The model was trained on 2018-2020 data "
#     "and uses only information known after qualifying.",
# ]
