/*
* Copyright (C) 2025 Visual Computing Research Center, Shenzhen University
*
* This program is free software: you can redistribute it and/or modify
* it under the terms of the GNU Affero General Public License as published
* by the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU Affero General Public License for more details.
*
* You should have received a copy of the GNU Affero General Public License
* along with this program. If not, see <https://www.gnu.org/licenses/>.
*/

#include "Editor/Panels/VCCSimPanelSelection.h"
#include "Pawns/FlashPawn.h"
#include "Pawns/SimLookAtPath.h"
#include "Utils/VCCSimUIHelpers.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SCheckBox.h"
#include "Widgets/Input/SNumericEntryBox.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SWrapBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Text/STextBlock.h"
#include "Widgets/Views/STableRow.h"

namespace
{
    TSharedRef<SWidget> MakeDoubleWell(
        TFunction<double()> GetFn,
        TFunction<void(double)> SetFn,
        const FString& ToolTip = FString())
    {
        TSharedRef<SNumericEntryBox<double>> Box = SNew(SNumericEntryBox<double>)
            .AllowSpin(false)
            .MinDesiredValueWidth(40.f)
            .Font(FVCCSimUIHelpers::FontLabel())
            .Value_Lambda([GetFn]() { return TOptional<double>(GetFn()); })
            .OnValueCommitted_Lambda([SetFn](double V, ETextCommit::Type) { SetFn(V); });

        if (!ToolTip.IsEmpty())
        {
            Box->SetToolTipText(FText::FromString(ToolTip));
        }
        return FVCCSimUIHelpers::CreateWell(Box, FMargin(3.f, 1.f));
    }
}

TSharedRef<SWidget> FVCCSimPanelSelection::CreateSelectionPanel()
{
    return SNew(SVerticalBox)

        // Card 1: FlashPawn, Camera Channels & Resolution
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            FVCCSimUIHelpers::CreateCard(
                TEXT("Camera Rig & Channels"),
                SNew(SVerticalBox)
                + SVerticalBox::Slot().AutoHeight()
                [
                    CreatePawnSelectPanel()
                ]
                + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 8.f))
                [
                    FVCCSimUIHelpers::CreateSeparator()
                ]
                + SVerticalBox::Slot().AutoHeight()
                [
                    CreateCameraSelectPanel()
                ],
                FVCCSimUIHelpers::CreateStatusBadge(
                    [this]()
                    {
                        const int32 N = GetActiveCameraCount();
                        return FText::FromString(FString::Printf(TEXT("%d active"), N));
                    },
                    [this]()
                    {
                        return GetActiveCameraCount() > 0
                            ? FVCCSimUIHelpers::ColorSuccess()
                            : FVCCSimUIHelpers::ColorTextMuted();
                    }))
        ]

        // Card 2: Target Actors & Bounds
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            FVCCSimUIHelpers::CreateCard(
                TEXT("Target Actors"),
                CreateTargetActorListPanel(),
                FVCCSimUIHelpers::CreateStatusBadge(
                    [this]()
                    {
                        return FText::FromString(FString::Printf(
                            TEXT("%d / %d"), GetEnabledTargetActorCount(), TargetActorItems.Num()));
                    },
                    [this]()
                    {
                        return GetEnabledTargetActorCount() > 0
                            ? FVCCSimUIHelpers::ColorSuccess()
                            : FVCCSimUIHelpers::ColorTextMuted();
                    }))
        ]

        // Card 3: Manual Ground Actors Override (collapsible)
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            CreateGroundActorListPanel()
        ]

        // Card 4: LookAt Path (collapsible)
        + SVerticalBox::Slot()
        .AutoHeight()
        [
            CreateLookAtSelectPanel()
        ];
}

// ============================================================================
// FLASHPAWN SELECTOR
// ============================================================================

TSharedRef<SWidget> FVCCSimPanelSelection::CreatePawnSelectPanel()
{
    return SNew(SHorizontalBox)
        + SHorizontalBox::Slot()
        .FillWidth(1.0f)
        .VAlign(VAlign_Center)
        .Padding(FMargin(0.f, 0.f, 6.f, 0.f))
        [
            FVCCSimUIHelpers::CreateWell(
                SNew(STextBlock)
                .Text_Lambda([this]()
                {
                    AFlashPawn* Pawn = SelectedFlashPawn.Get();
                    return FText::FromString(Pawn ? Pawn->GetActorLabel() : TEXT("None selected"));
                })
                .Font(FVCCSimUIHelpers::FontMono())
                .ColorAndOpacity_Lambda([this]()
                {
                    return FSlateColor(SelectedFlashPawn.IsValid()
                        ? FVCCSimUIHelpers::ColorTextPrimary()
                        : FVCCSimUIHelpers::ColorTextMuted());
                }),
                FMargin(7.f, 5.f))
        ]
        + SHorizontalBox::Slot()
        .AutoWidth()
        .VAlign(VAlign_Center)
        .Padding(FMargin(0.f, 0.f, 4.f, 0.f))
        [
            FVCCSimUIHelpers::CreateToggleChip(
                TEXT("Pick"),
                TEXT("Toggle viewport picking mode, then click a FlashPawn actor in the level"),
                [this]() { return bSelectingFlashPawn; },
                [this]()
                {
                    OnSelectFlashPawnToggleChanged(
                        bSelectingFlashPawn ? ECheckBoxState::Unchecked : ECheckBoxState::Checked);
                })
        ]
        + SHorizontalBox::Slot()
        .AutoWidth()
        .VAlign(VAlign_Center)
        [
            FVCCSimUIHelpers::CreateDynamicButton(
                [this]() { return FText::FromString(bIsWarmedUp ? TEXT("Ready") : TEXT("Warmup")); },
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this]() { WarmupCameras(); return FReply::Handled(); },
                [this]() { return SelectedFlashPawn.IsValid(); },
                TEXT("Initialize and warm up all camera RenderTargets on the selected FlashPawn"),
                FMargin(8.f, 4.f))
        ];
}

// ============================================================================
// CAMERA CHANNELS, OPTIONS & RESOLUTION
// ============================================================================

TSharedRef<SWidget> FVCCSimPanelSelection::CreateCameraSelectPanel()
{
    return SNew(SVerticalBox)

        // Responsive wrapping camera channel chips
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            CreateCameraStatusRow()
        ]

        // Camera capture options (SSAA 2x + RGB Camera Class)
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            SNew(SWrapBox)
            .UseAllottedSize(true)
            .InnerSlotPadding(FVector2D(6.f, 5.f))

            + SWrapBox::Slot()
            [
                FVCCSimUIHelpers::CreateToggleChip(
                    TEXT("SSAA 2x"),
                    TEXT("Render BaseColor / BaseColorLinear / RGBLinear / MatProps / Normal / Shading at 2x2 "
                         "and box-downsample to target size (4-spp anti-aliasing). Depth & Seg stay 1-spp."),
                    [this]() { return bUseCameraSSAA; },
                    [this]() { ApplyCameraSSAA(!bUseCameraSSAA); },
                    [this]() { return SelectedFlashPawn.IsValid(); })
            ]

            + SWrapBox::Slot()
            [
                FVCCSimUIHelpers::CreateToggleChip(
                    TEXT("RGB Cam Class"),
                    TEXT("Use URGBCameraComponent SceneCapture instead of direct editor-viewport RGB capture."),
                    [this]() { return bUseRGBCameraClass; },
                    [this]()
                    {
                        OnUseRGBCameraClassCheckboxChanged(
                            bUseRGBCameraClass ? ECheckBoxState::Unchecked : ECheckBoxState::Checked);
                    },
                    [this]() { return bHasRGBCamera && bUseRGBCamera; })
            ]
        ]

        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            FVCCSimUIHelpers::CreateSeparator()
        ]

        // Resolution label
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 4.f))
        [
            FVCCSimUIHelpers::CreateSectionHeader(TEXT("Capture Resolution"))
        ]

        // Width x Height + Apply
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 5.f))
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot().FillWidth(1.f).VAlign(VAlign_Center)
            [
                FVCCSimUIHelpers::CreateWell(
                    SNew(SNumericEntryBox<int32>)
                    .AllowSpin(false)
                    .MinDesiredValueWidth(42.f)
                    .Font(FVCCSimUIHelpers::FontLabel())
                    .MinValue(64).MaxValue(8192)
                    .IsEnabled_Lambda([this]() { return SelectedFlashPawn.IsValid(); })
                    .Value_Lambda([this]() { return TOptional<int32>(TargetCameraWidth); })
                    .OnValueChanged_Lambda([this](int32 V) { TargetCameraWidth = FMath::Clamp(V, 64, 8192); })
                    .OnValueCommitted_Lambda([this](int32 V, ETextCommit::Type) { TargetCameraWidth = FMath::Clamp(V, 64, 8192); }),
                    FMargin(4.f, 1.f))
            ]
            + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(FMargin(5.f, 0.f))
            [
                SNew(STextBlock)
                .Text(FText::FromString(TEXT("×")))
                .Font(FVCCSimUIHelpers::FontLabel())
                .ColorAndOpacity(FVCCSimUIHelpers::ColorTextMuted())
            ]
            + SHorizontalBox::Slot().FillWidth(1.f).VAlign(VAlign_Center).Padding(FMargin(0.f, 0.f, 6.f, 0.f))
            [
                FVCCSimUIHelpers::CreateWell(
                    SNew(SNumericEntryBox<int32>)
                    .AllowSpin(false)
                    .MinDesiredValueWidth(42.f)
                    .Font(FVCCSimUIHelpers::FontLabel())
                    .MinValue(64).MaxValue(8192)
                    .IsEnabled_Lambda([this]() { return SelectedFlashPawn.IsValid(); })
                    .Value_Lambda([this]() { return TOptional<int32>(TargetCameraHeight); })
                    .OnValueChanged_Lambda([this](int32 V) { TargetCameraHeight = FMath::Clamp(V, 64, 8192); })
                    .OnValueCommitted_Lambda([this](int32 V, ETextCommit::Type) { TargetCameraHeight = FMath::Clamp(V, 64, 8192); }),
                    FMargin(4.f, 1.f))
            ]
            + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)
            [
                FVCCSimUIHelpers::CreateActionButton(
                    TEXT("Apply"),
                    FVCCSimUIHelpers::GetSuccessButtonStyle(),
                    [this]() { return OnApplyCameraResolutionClicked(); },
                    [this]() { return SelectedFlashPawn.IsValid(); },
                    TEXT("Apply Width × Height to ALL camera components on the selected FlashPawn and resize their RenderTargets"),
                    FMargin(10.f, 4.f))
            ]
        ]

        // Quick resolution presets (equal width, never clips)
        + SVerticalBox::Slot()
        .AutoHeight()
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
            [
                FVCCSimUIHelpers::CreateActionButton(
                    TEXT("720p"),
                    FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                    [this]() { ApplyCameraResolution(1280, 720); return FReply::Handled(); },
                    [this]() { return SelectedFlashPawn.IsValid(); },
                    TEXT("One-click apply 1280×720 to all cameras"),
                    FMargin(6.f, 3.f))
            ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(2.f, 0.f))
            [
                FVCCSimUIHelpers::CreateActionButton(
                    TEXT("1080p"),
                    FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                    [this]() { ApplyCameraResolution(1920, 1080); return FReply::Handled(); },
                    [this]() { return SelectedFlashPawn.IsValid(); },
                    TEXT("One-click apply 1920×1080 to all cameras"),
                    FMargin(6.f, 3.f))
            ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(4.f, 0.f, 0.f, 0.f))
            [
                FVCCSimUIHelpers::CreateActionButton(
                    TEXT("2K"),
                    FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                    [this]() { ApplyCameraResolution(2560, 1440); return FReply::Handled(); },
                    [this]() { return SelectedFlashPawn.IsValid(); },
                    TEXT("One-click apply 2560×1440 to all cameras"),
                    FMargin(6.f, 3.f))
            ]
        ];
}

TSharedRef<SWidget> FVCCSimPanelSelection::CreateCameraStatusRow()
{
    auto MakeCamChip = [](
        const FString& Name,
        const FString& Tip,
        TFunction<bool()> HasFn,
        TFunction<bool()> UseFn,
        TFunction<void()> ToggleFn) -> TSharedRef<SWidget>
    {
        return FVCCSimUIHelpers::CreateToggleChip(
            Name, Tip, MoveTemp(UseFn), MoveTemp(ToggleFn), nullptr, MoveTemp(HasFn), /*bUseSuccessAccent=*/true);
    };

    return SNew(SWrapBox)
        .UseAllottedSize(true)
        .InnerSlotPadding(FVector2D(5.f, 5.f))

        + SWrapBox::Slot()
        [
            MakeCamChip(TEXT("RGB"), TEXT("sRGB color image (PNG)"),
                [this]() { return bHasRGBCamera; },
                [this]() { return bUseRGBCamera; },
                [this]() { OnRGBCameraCheckboxChanged(bUseRGBCamera ? ECheckBoxState::Unchecked : ECheckBoxState::Checked); })
        ]
        + SWrapBox::Slot()
        [
            MakeCamChip(TEXT("Depth"), TEXT("Linear metric depth in meters (EXR)"),
                [this]() { return bHasDepthCamera; },
                [this]() { return bUseDepthCamera; },
                [this]() { OnDepthCameraCheckboxChanged(bUseDepthCamera ? ECheckBoxState::Unchecked : ECheckBoxState::Checked); })
        ]
        + SWrapBox::Slot()
        [
            MakeCamChip(TEXT("Seg"), TEXT("Semantic / instance segmentation (PNG)"),
                [this]() { return bHasSegmentationCamera; },
                [this]() { return bUseSegmentationCamera; },
                [this]() { OnSegmentationCameraCheckboxChanged(bUseSegmentationCamera ? ECheckBoxState::Unchecked : ECheckBoxState::Checked); })
        ]
        + SWrapBox::Slot()
        [
            MakeCamChip(TEXT("Normal"), TEXT("World-space surface normal (EXR)"),
                [this]() { return bHasNormalCamera; },
                [this]() { return bUseNormalCamera; },
                [this]() { OnNormalCameraCheckboxChanged(bUseNormalCamera ? ECheckBoxState::Unchecked : ECheckBoxState::Checked); })
        ]
        + SWrapBox::Slot()
        [
            MakeCamChip(TEXT("BaseColor"), TEXT("sRGB G-Buffer albedo (PNG)"),
                [this]() { return bHasBaseColorCamera; },
                [this]() { return bUseBaseColorCamera; },
                [this]() { OnBaseColorCameraCheckboxChanged(bUseBaseColorCamera ? ECheckBoxState::Unchecked : ECheckBoxState::Checked); })
        ]
        + SWrapBox::Slot()
        [
            MakeCamChip(TEXT("MatProps"), TEXT("16-bit Metallic / Specular / Roughness (PNG)"),
                [this]() { return bHasMaterialPropertiesCamera; },
                [this]() { return bUseMaterialPropertiesCamera; },
                [this]() { OnMaterialPropertiesCameraCheckboxChanged(bUseMaterialPropertiesCamera ? ECheckBoxState::Unchecked : ECheckBoxState::Checked); })
        ]
        + SWrapBox::Slot()
        [
            MakeCamChip(TEXT("RGBLin"), TEXT("Linear HDR RGB (EXR)"),
                [this]() { return bHasRGBLinearCamera; },
                [this]() { return bUseRGBLinearCamera; },
                [this]() { OnRGBLinearCameraCheckboxChanged(bUseRGBLinearCamera ? ECheckBoxState::Unchecked : ECheckBoxState::Checked); })
        ]
        + SWrapBox::Slot()
        [
            MakeCamChip(TEXT("BaseColLin"), TEXT("Linear G-Buffer albedo (EXR)"),
                [this]() { return bHasBaseColorLinearCamera; },
                [this]() { return bUseBaseColorLinearCamera; },
                [this]() { OnBaseColorLinearCameraCheckboxChanged(bUseBaseColorLinearCamera ? ECheckBoxState::Unchecked : ECheckBoxState::Checked); })
        ]
        + SWrapBox::Slot()
        [
            MakeCamChip(TEXT("Shading"), TEXT("sRGB diffuse illumination with DiffuseScale (PNG)"),
                [this]() { return bHasShadingCamera; },
                [this]() { return bUseShadingCamera; },
                [this]() { OnShadingCameraCheckboxChanged(bUseShadingCamera ? ECheckBoxState::Unchecked : ECheckBoxState::Checked); })
        ];
}

// ============================================================================
// TARGET ACTORS & BOUNDS
// ============================================================================

TSharedRef<SWidget> FVCCSimPanelSelection::CreateTargetActorListPanel()
{
    return SNew(SVerticalBox)

        // Bounds & building-detection filters
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            CreateBoundsSelectPanel()
        ]

        // Target actors scroll list
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            SNew(SBox)
            .HeightOverride(112.f)
            [
                FVCCSimUIHelpers::CreateWell(
                    SAssignNew(TargetActorListView, SListView<TSharedPtr<FVCCSimTargetActorItem>>)
                    .ListItemsSource(&TargetActorItems)
                    .SelectionMode(ESelectionMode::None)
                    .OnGenerateRow_Lambda([this](TSharedPtr<FVCCSimTargetActorItem> Item,
                        const TSharedRef<STableViewBase>& Owner) -> TSharedRef<ITableRow>
                    {
                        return SNew(STableRow<TSharedPtr<FVCCSimTargetActorItem>>, Owner)
                        [
                            SNew(SHorizontalBox)
                            + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(FMargin(2.f, 1.f, 5.f, 1.f))
                            [
                                SNew(SCheckBox)
                                .ToolTipText(FText::FromString(TEXT("Include this actor in path generation and GT export")))
                                .IsChecked_Lambda([Item]()
                                {
                                    return (Item.IsValid() && Item->bEnabled)
                                        ? ECheckBoxState::Checked : ECheckBoxState::Unchecked;
                                })
                                .OnCheckStateChanged_Lambda([this, Item](ECheckBoxState NewState)
                                {
                                    if (Item.IsValid())
                                    {
                                        Item->bEnabled = (NewState == ECheckBoxState::Checked);
                                        SaveTargetActorsToConfig();
                                    }
                                })
                            ]
                            + SHorizontalBox::Slot().FillWidth(1.f).VAlign(VAlign_Center).Padding(FMargin(2.f, 0.f))
                            [
                                SNew(STextBlock)
                                .Text(FText::FromString(Item.IsValid() ? Item->Label : FString()))
                                .ColorAndOpacity_Lambda([Item]()
                                {
                                    return FSlateColor((Item.IsValid() && Item->bEnabled)
                                        ? FVCCSimUIHelpers::ColorTextPrimary()
                                        : FVCCSimUIHelpers::ColorTextMuted());
                                })
                                .Font(FVCCSimUIHelpers::FontMono())
                            ]
                            + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)
                            [
                                SNew(SButton)
                                .ButtonStyle(&FVCCSimUIHelpers::GetGhostButtonStyle())
                                .ContentPadding(FMargin(5.f, 1.f))
                                .OnClicked_Lambda([this, Item]() -> FReply
                                {
                                    if (Item.IsValid())
                                    {
                                        TargetActorItems.Remove(Item);
                                        if (TargetActorListView.IsValid())
                                            TargetActorListView->RequestListRefresh();
                                        SaveTargetActorsToConfig();
                                    }
                                    return FReply::Handled();
                                })
                                [
                                    SNew(STextBlock)
                                    .Text(FText::FromString(TEXT("×")))
                                    .Font(FVCCSimUIHelpers::FontButton())
                                    .ColorAndOpacity(FVCCSimUIHelpers::ColorDanger())
                                ]
                            ]
                        ];
                    }),
                    FMargin(3.f))
            ]
        ]

        // Debug inspection & level utilities (auto-wrapping toolbar)
        + SVerticalBox::Slot()
        .AutoHeight()
        [
            SNew(SWrapBox)
            .UseAllottedSize(true)
            .InnerSlotPadding(FVector2D(5.f, 5.f))

            + SWrapBox::Slot()
            [
                FVCCSimUIHelpers::CreateDynamicButton(
                    [this]() { return FText::FromString(HighlightActor.IsValid() ? TEXT("Hide Boxes") : TEXT("Highlight")); },
                    FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                    [this]() { return OnHighlightTargetsClicked(); },
                    [this]() { return TargetActorItems.Num() > 0 || HighlightActor.IsValid(); },
                    TEXT("Toggle debug boxes: building colors = detected buildings, green = unmatched structure, "
                         "brown = ground, gray = disabled, red = in-box unlisted exportable mesh"),
                    FMargin(8.f, 4.f))
            ]
            + SWrapBox::Slot()
            [
                FVCCSimUIHelpers::CreateDynamicButton(
                    [this]()
                    {
                        const bool bAnyHidden = HiddenUnmatchedActors.ContainsByPredicate(
                            [](const TWeakObjectPtr<AActor>& WA) { return WA.IsValid(); });
                        return FText::FromString(bAnyHidden ? TEXT("Show Unmatched") : TEXT("Hide Unmatched"));
                    },
                    FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                    [this]() { return OnHideUnmatchedActorsClicked(); },
                    [this]()
                    {
                        const bool bAnyHidden = HiddenUnmatchedActors.ContainsByPredicate(
                            [](const TWeakObjectPtr<AActor>& WA) { return WA.IsValid(); });
                        return TargetActorItems.Num() > 0 || bAnyHidden;
                    },
                    TEXT("Temporarily hide green (unmatched non-ground) actors to inspect detected buildings"),
                    FMargin(8.f, 4.f))
            ]
            + SWrapBox::Slot()
            [
                FVCCSimUIHelpers::CreateDynamicButton(
                    [this]()
                    {
                        const bool bAnyHidden = HiddenGroundActors.ContainsByPredicate(
                            [](const TWeakObjectPtr<AActor>& WA) { return WA.IsValid(); });
                        return FText::FromString(bAnyHidden ? TEXT("Show Ground") : TEXT("Hide Ground"));
                    },
                    FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                    [this]() { return OnHideGroundActorsClicked(); },
                    [this]()
                    {
                        const bool bAnyHidden = HiddenGroundActors.ContainsByPredicate(
                            [](const TWeakObjectPtr<AActor>& WA) { return WA.IsValid(); });
                        return TargetActorItems.Num() > 0 || bAnyHidden;
                    },
                    TEXT("Temporarily hide ground-classified actors to verify building clustering"),
                    FMargin(8.f, 4.f))
            ]
            + SWrapBox::Slot()
            [
                FVCCSimUIHelpers::CreateActionButton(
                    TEXT("Recompute"),
                    FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                    [this]() { return OnForceRecomputeClicked(); },
                    nullptr,
                    TEXT("Invalidate building-detection cache and refresh highlight if active"),
                    FMargin(8.f, 4.f))
            ]
            + SWrapBox::Slot()
            [
                FVCCSimUIHelpers::CreateActionButton(
                    TEXT("Fix Labels"),
                    FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                    [this]() { return OnFixDuplicateLabelsClicked(); },
                    nullptr,
                    TEXT("Rename actors sharing duplicate labels so target selection and GT export resolve every actor uniquely"),
                    FMargin(8.f, 4.f))
            ]
        ];
}

TSharedRef<SWidget> FVCCSimPanelSelection::CreateBoundsSelectPanel()
{
    auto AxisHeader = [](const FString& Axis, const FLinearColor& Color) -> TSharedRef<SWidget>
    {
        return SNew(STextBlock)
            .Text(FText::FromString(Axis))
            .Justification(ETextJustify::Center)
            .Font(FVCCSimUIHelpers::FontSubHeader())
            .ColorAndOpacity(Color);
    };

    auto LabeledTriplet = [](const FString& RowLabel,
        TSharedRef<SWidget> X, TSharedRef<SWidget> Y, TSharedRef<SWidget> Z) -> TSharedRef<SWidget>
    {
        return SNew(SHorizontalBox)
            + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(FMargin(0.f, 0.f, 6.f, 0.f))
            [
                SNew(STextBlock)
                .Text(FText::FromString(RowLabel))
                .MinDesiredWidth(26.f)
                .Font(FVCCSimUIHelpers::FontMicroLabel())
                .ColorAndOpacity(FVCCSimUIHelpers::ColorTextSecondary())
            ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 3.f, 0.f)) [ X ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(1.5f, 0.f))          [ Y ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(3.f, 0.f, 0.f, 0.f)) [ Z ];
    };

    return SNew(SVerticalBox)

        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 2.f))
        [
            FVCCSimUIHelpers::CreateSectionHeader(TEXT("Bounding Box (UE cm)"))
        ]

        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 1.f, 0.f, 2.f))
        [
            LabeledTriplet(TEXT(""),
                AxisHeader(TEXT("X"), FVCCSimUIHelpers::ColorDanger()),
                AxisHeader(TEXT("Y"), FVCCSimUIHelpers::ColorSuccess()),
                AxisHeader(TEXT("Z"), FVCCSimUIHelpers::ColorAccent()))
        ]

        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 3.f))
        [
            LabeledTriplet(TEXT("Min"),
                MakeDoubleWell([this]() { return BoundsMin.X; }, [this](double V) { BoundsMin.X = V; SaveTargetActorsToConfig(); }),
                MakeDoubleWell([this]() { return BoundsMin.Y; }, [this](double V) { BoundsMin.Y = V; SaveTargetActorsToConfig(); }),
                MakeDoubleWell([this]() { return BoundsMin.Z; }, [this](double V) { BoundsMin.Z = V; SaveTargetActorsToConfig(); }))
        ]

        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            LabeledTriplet(TEXT("Max"),
                MakeDoubleWell([this]() { return BoundsMax.X; }, [this](double V) { BoundsMax.X = V; SaveTargetActorsToConfig(); }),
                MakeDoubleWell([this]() { return BoundsMax.Y; }, [this](double V) { BoundsMax.Y = V; SaveTargetActorsToConfig(); }),
                MakeDoubleWell([this]() { return BoundsMax.Z; }, [this](double V) { BoundsMax.Z = V; SaveTargetActorsToConfig(); }))
        ]

        // Building detection parameters (3 compact micro-fields)
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
            [
                FVCCSimUIHelpers::CreateLabeledField(
                    TEXT("Min H (m)"),
                    MakeDoubleWell(
                        [this]() { return MinBuildingHeight / 100.0; },
                        [this](double V) { MinBuildingHeight = FMath::Max(0.f, (float)(V * 100.0)); SaveTargetActorsToConfig(); }),
                    TEXT("Minimum cluster height (meters) to qualify as a building for facade orbits"))
            ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(2.f, 0.f))
            [
                FVCCSimUIHelpers::CreateLabeledField(
                    TEXT("Min W (m)"),
                    MakeDoubleWell(
                        [this]() { return MinBuildingFootprint / 100.0; },
                        [this](double V) { MinBuildingFootprint = FMath::Max(0.f, (float)(V * 100.0)); SaveTargetActorsToConfig(); }),
                    TEXT("Minimum cluster footprint width (meters) to qualify as a building"))
            ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(4.f, 0.f, 0.f, 0.f))
            [
                FVCCSimUIHelpers::CreateLabeledField(
                    TEXT("Gap (cm)"),
                    MakeDoubleWell(
                        [this]() { return (double)ConnectGap; },
                        [this](double V) { ConnectGap = FMath::Max(0.f, (float)V); SaveTargetActorsToConfig(); }),
                    TEXT("Max OBB gap (cm) to merge adjacent structure pieces into one building"))
            ]
        ]

        // Add / Clear actions
        + SVerticalBox::Slot()
        .AutoHeight()
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
            [
                FVCCSimUIHelpers::CreateActionButton(
                    TEXT("+ Selected"),
                    FVCCSimUIHelpers::GetSuccessButtonStyle(),
                    [this]() { return OnAddTargetActorsClicked(); },
                    nullptr,
                    TEXT("Add actors currently selected in the viewport"),
                    FMargin(6.f, 4.f))
            ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
            [
                FVCCSimUIHelpers::CreateActionButton(
                    TEXT("+ In Bounds"),
                    FVCCSimUIHelpers::GetSuccessButtonStyle(),
                    [this]() { return OnAddTargetActorsInBoundsClicked(); },
                    nullptr,
                    TEXT("Add every mesh actor whose bounds center falls inside the world-space bounding box"),
                    FMargin(6.f, 4.f))
            ]
            + SHorizontalBox::Slot().AutoWidth()
            [
                FVCCSimUIHelpers::CreateActionButton(
                    TEXT("Clear"),
                    FVCCSimUIHelpers::GetDangerButtonStyle(),
                    [this]() -> FReply
                    {
                        TargetActorItems.Empty();
                        if (TargetActorListView.IsValid())
                            TargetActorListView->RequestListRefresh();
                        SaveTargetActorsToConfig();
                        return FReply::Handled();
                    },
                    [this]() { return TargetActorItems.Num() > 0; },
                    TEXT("Clear all target actors from the list"),
                    FMargin(8.f, 4.f))
            ]
        ];
}

// ============================================================================
// MANUAL GROUND ACTORS (COLLAPSIBLE CARD)
// ============================================================================

TSharedRef<SWidget> FVCCSimPanelSelection::CreateGroundActorListPanel()
{
    return FVCCSimUIHelpers::CreateCollapsibleCard(
        TEXT("Ground Actors (Manual Override)"),
        SNew(SVerticalBox)
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 6.f))
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 4.f, 0.f))
            [
                FVCCSimUIHelpers::CreateActionButton(
                    TEXT("+ Add Selected as Ground"),
                    FVCCSimUIHelpers::GetSuccessButtonStyle(),
                    [this]() { return OnAddGroundActorsClicked(); },
                    nullptr,
                    TEXT("Force viewport-selected actors to count as ground (excluded from building detection & Skip Ground survey)"),
                    FMargin(8.f, 4.f))
            ]
            + SHorizontalBox::Slot().AutoWidth()
            [
                FVCCSimUIHelpers::CreateActionButton(
                    TEXT("Clear"),
                    FVCCSimUIHelpers::GetDangerButtonStyle(),
                    [this]() -> FReply
                    {
                        GroundActorItems.Empty();
                        if (GroundActorListView.IsValid())
                            GroundActorListView->RequestListRefresh();
                        SaveTargetActorsToConfig();
                        return FReply::Handled();
                    },
                    [this]() { return GroundActorItems.Num() > 0; },
                    TEXT("Clear all manual ground overrides"),
                    FMargin(8.f, 4.f))
            ]
        ]
        + SVerticalBox::Slot()
        .AutoHeight()
        [
            SNew(SBox)
            .HeightOverride(76.f)
            [
                FVCCSimUIHelpers::CreateWell(
                    SAssignNew(GroundActorListView, SListView<TSharedPtr<FString>>)
                    .ListItemsSource(&GroundActorItems)
                    .SelectionMode(ESelectionMode::None)
                    .OnGenerateRow_Lambda([this](TSharedPtr<FString> Item,
                        const TSharedRef<STableViewBase>& Owner) -> TSharedRef<ITableRow>
                    {
                        return SNew(STableRow<TSharedPtr<FString>>, Owner)
                        [
                            SNew(SHorizontalBox)
                            + SHorizontalBox::Slot().FillWidth(1.f).VAlign(VAlign_Center).Padding(FMargin(4.f, 1.f))
                            [
                                SNew(STextBlock)
                                .Text(FText::FromString(Item.IsValid() ? *Item : FString()))
                                .ColorAndOpacity(FVCCSimUIHelpers::ColorAmber())
                                .Font(FVCCSimUIHelpers::FontMono())
                            ]
                            + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)
                            [
                                SNew(SButton)
                                .ButtonStyle(&FVCCSimUIHelpers::GetGhostButtonStyle())
                                .ContentPadding(FMargin(5.f, 1.f))
                                .OnClicked_Lambda([this, Item]() -> FReply
                                {
                                    if (Item.IsValid())
                                    {
                                        GroundActorItems.Remove(Item);
                                        if (GroundActorListView.IsValid())
                                            GroundActorListView->RequestListRefresh();
                                        SaveTargetActorsToConfig();
                                    }
                                    return FReply::Handled();
                                })
                                [
                                    SNew(STextBlock)
                                    .Text(FText::FromString(TEXT("×")))
                                    .Font(FVCCSimUIHelpers::FontButton())
                                    .ColorAndOpacity(FVCCSimUIHelpers::ColorDanger())
                                ]
                            ]
                        ];
                    }),
                    FMargin(3.f))
            ]
        ],
        bGroundActorSectionExpanded,
        FVCCSimUIHelpers::CreateStatusBadge(
            [this]() { return FText::FromString(FString::Printf(TEXT("%d forced"), GroundActorItems.Num())); },
            [this]()
            {
                return GroundActorItems.Num() > 0
                    ? FVCCSimUIHelpers::ColorAmber()
                    : FVCCSimUIHelpers::ColorTextMuted();
            }));
}

// ============================================================================
// LOOKAT PATH (COLLAPSIBLE CARD)
// ============================================================================

TSharedRef<SWidget> FVCCSimPanelSelection::CreateLookAtSelectPanel()
{
    return FVCCSimUIHelpers::CreateCollapsibleCard(
        TEXT("LookAt Path"),
        SNew(SHorizontalBox)
        + SHorizontalBox::Slot()
        .FillWidth(1.0f)
        .VAlign(VAlign_Center)
        .Padding(FMargin(0.f, 0.f, 6.f, 0.f))
        [
            FVCCSimUIHelpers::CreateWell(
                SNew(STextBlock)
                .Text_Lambda([this]()
                {
                    AVCCSimLookAtPath* LookAt = SelectedLookAtPath.Get();
                    return FText::FromString(LookAt ? LookAt->GetActorLabel() : TEXT("None selected"));
                })
                .Font(FVCCSimUIHelpers::FontMono())
                .ColorAndOpacity_Lambda([this]()
                {
                    return FSlateColor(SelectedLookAtPath.IsValid()
                        ? FVCCSimUIHelpers::ColorTextPrimary()
                        : FVCCSimUIHelpers::ColorTextMuted());
                }),
                FMargin(7.f, 5.f))
        ]
        + SHorizontalBox::Slot()
        .AutoWidth()
        .VAlign(VAlign_Center)
        [
            FVCCSimUIHelpers::CreateToggleChip(
                TEXT("Pick"),
                TEXT("Toggle viewport picking mode, then click a VCCSimLookAtPath actor in the level"),
                [this]() { return bSelectingLookAtPath; },
                [this]()
                {
                    OnSelectLookAtToggleChanged(
                        bSelectingLookAtPath ? ECheckBoxState::Unchecked : ECheckBoxState::Checked);
                })
        ],
        bLookAtSectionExpanded,
        FVCCSimUIHelpers::CreateStatusBadge(
            [this]()
            {
                return FText::FromString(SelectedLookAtPath.IsValid() ? TEXT("Linked") : TEXT("Optional"));
            },
            [this]()
            {
                return SelectedLookAtPath.IsValid()
                    ? FVCCSimUIHelpers::ColorAccent()
                    : FVCCSimUIHelpers::ColorTextMuted();
            }));
}
